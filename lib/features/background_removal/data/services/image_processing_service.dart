import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

import '../../domain/entities/background_removal_result.dart';
import '../../domain/entities/matting_metrics.dart';
import '../models/alpha_refinement_config.dart';
import '../models/modnet_model_spec.dart';
import '../models/pphumanseg_model_spec.dart';
import '../models/u2netp_model_spec.dart';
import 'alpha_refinement_service.dart';
import 'modnet_service.dart';

/// Exception thrown during image decoding, resizing, compositing, or encoding.
class ImageProcessingException implements Exception {
  const ImageProcessingException(
    this.message, {
    this.isOutOfMemory = false,
    this.cause,
  });

  final String message;
  final bool isOutOfMemory;
  final Object? cause;

  @override
  String toString() => 'ImageProcessingException: $message';
}

/// Request payload sent to the background processing isolate.
class IsolateProcessingRequest {
  const IsolateProcessingRequest({
    required this.sourcePath,
    required this.outputPngPath,
    required this.sessionAddress,
    this.ppHumanSegSessionAddress,
    this.u2netpSessionAddress,
    required this.executionProvider,
    required this.config,
    required this.sendPort,
  });

  final String sourcePath;
  final String outputPngPath;
  final int sessionAddress;
  final int? ppHumanSegSessionAddress;
  final int? u2netpSessionAddress;
  final String executionProvider;
  final AlphaRefinementConfig config;
  final SendPort sendPort;
}

/// Handles full-resolution decoding, orientation baking, MODNet preprocessing,
/// guided alpha compositing, and lossless PNG export without blocking the UI.
class ImageProcessingService {
  const ImageProcessingService();

  /// Entry point executed inside a worker isolate.
  static Future<void> processInIsolate(
    IsolateProcessingRequest request,
  ) async {
    final sendPort = request.sendPort;
    final totalWatch = Stopwatch()..start();

    try {
      void emitProgress(ProcessingStage stage, [double? progress]) {
        sendPort.send({
          'type': 'progress',
          'stage': stage.index,
          'progress': progress ?? stage.defaultProgress,
        });
      }

      // 1. Decode original photo & normalize EXIF orientation without copying unnecessarily.
      emitProgress(ProcessingStage.decodingImage, 0.15);
      final decodeWatch = Stopwatch()..start();

      final sourceFile = File(request.sourcePath);
      if (!await sourceFile.exists()) {
        throw const ImageProcessingException('Selected image file not found.');
      }

      Uint8List? encodedBytes = await sourceFile.readAsBytes();
      final headerExifOrientation =
          img.decodeJpgExif(encodedBytes)?.imageIfd.orientation;
      final decoded = img.decodeImage(encodedBytes);
      encodedBytes = null; // Allow GC of raw file bytes immediately.

      if (decoded == null) {
        throw const ImageProcessingException(
          'Unsupported or corrupted image format.',
        );
      }

      final decodedOrientation = decoded.exif.imageIfd.hasOrientation
          ? (decoded.exif.imageIfd.orientation ?? 1)
          : 1;
      final origOrientation = headerExifOrientation ?? decodedOrientation;

      // Only bake orientation when orientation != 1 to avoid duplicating 48MP buffers.
      img.Image? workingOrig = decodedOrientation != 1
          ? img.bakeOrientation(decoded)
          : decoded;

      final origW = workingOrig.width;
      final origH = workingOrig.height;
      final iccProfile = workingOrig.iccProfile;
      final preservedTextData = _buildPreservedTextMetadata(workingOrig);

      // Build screen-sized preview of the orientation-corrected original photo.
      final previewSize = _computeScaledSize(
        origW,
        origH,
        request.config.maxPreviewDimension,
      );
      final origPreviewImg = (previewSize.width == origW &&
              previewSize.height == origH)
          ? workingOrig
          : img.copyResize(
              workingOrig,
              width: previewSize.width,
              height: previewSize.height,
              interpolation: img.Interpolation.linear,
            );
      final originalPreviewBytes = Uint8List.fromList(
        img.encodeJpg(origPreviewImg, quality: 92),
      );
      decodeWatch.stop();

      // 2. Ultra AI Triple-Model Pipeline:
      //    Step 2a: Compute low-light shadow-lift gamma (ONLY for resized AI inputs;
      //    never touches original full-res RGB output!) and run ultra-fast PP-HumanSeg
      //    human gate (~15ms with Flip-TTA). Falls back to U2NetP on non-human scenes.
      emitProgress(ProcessingStage.runningInference, 0.32);
      final infWatch = Stopwatch()..start();
      final refSize = _computeScaledSize(
        origW,
        origH,
        request.config.maxWorkingDimension,
      );

      final ppImg = img.copyResize(
        workingOrig,
        width: PPHumanSegModelSpec.inputSize,
        height: PPHumanSegModelSpec.inputSize,
        interpolation: img.Interpolation.linear,
      );
      final double aiGamma = request.config.enableLowLightBoost
          ? _computeLowLightGamma(ppImg)
          : 1.0;

      Float32List? ppRaw;
      Float32List? ppWorking;
      bool hasHuman = false;
      if (request.ppHumanSegSessionAddress != null) {
        ppRaw = _runPPHumanSegWithOptionalTta(
          ppImg: ppImg,
          sessionAddress: request.ppHumanSegSessionAddress!,
          gamma: aiGamma,
          enableFlipTta: request.config.enableFlipTta,
        );
        AlphaRefinementService.clampMaskBorder(
          ppRaw,
          PPHumanSegModelSpec.inputSize,
          PPHumanSegModelSpec.inputSize,
        );
        ppWorking = AlphaRefinementService.upsampleBicubic(
          ppRaw,
          PPHumanSegModelSpec.inputSize,
          PPHumanSegModelSpec.inputSize,
          refSize.width,
          refSize.height,
        );
        var humanPixels = 0;
        for (var i = 0; i < ppWorking.length; i++) {
          if (ppWorking[i] > 0.45) humanPixels++;
        }
        hasHuman = (humanPixels / ppWorking.length) > 0.008;
      }

      Float32List? u2pAlpha;
      Float32List? u2pWorking;
      if (!hasHuman && request.u2netpSessionAddress != null) {
        final u2pImg = img.copyResize(
          workingOrig,
          width: U2NetPModelSpec.inputSize,
          height: U2NetPModelSpec.inputSize,
          interpolation: img.Interpolation.linear,
        );
        Float32List? u2pNchw = _imageToU2NetPNchw(u2pImg, gamma: aiGamma);
        u2pAlpha = ModnetService.runU2NetPSync(
          sessionAddress: request.u2netpSessionAddress!,
          nchwInput: u2pNchw,
        );
        u2pNchw = null;
        AlphaRefinementService.removeDisconnectedIslands(
          u2pAlpha,
          U2NetPModelSpec.inputSize,
          U2NetPModelSpec.inputSize,
          threshold: 0.25,
          minRelativeArea: 0.12,
        );
        u2pWorking = AlphaRefinementService.upsampleBicubic(
          u2pAlpha,
          U2NetPModelSpec.inputSize,
          U2NetPModelSpec.inputSize,
          refSize.width,
          refSize.height,
        );
      }

      // Step 2b: Check if foreground subject fills <48% of the frame (using the
      // complete human silhouette when present so limbs/clothes are never clipped).
      final ({int width, int height}) infSize;
      final Float32List workingModnetAlpha;

      final cropRect = hasHuman
          ? _computeSubjectCropRect(
              mask: ppRaw!,
              maskSize: PPHumanSegModelSpec.inputSize,
              origW: origW,
              origH: origH,
              threshold: 0.14,
            )
          : (u2pAlpha != null
              ? _computeSubjectCropRect(
                  mask: u2pAlpha,
                  maskSize: U2NetPModelSpec.inputSize,
                  origW: origW,
                  origH: origH,
                  threshold: 0.20,
                )
              : null);

      if (cropRect != null) {
        final cropW = cropRect.x1 - cropRect.x0;
        final cropH = cropRect.y1 - cropRect.y0;
        final cropped = img.copyCrop(
          workingOrig,
          x: cropRect.x0,
          y: cropRect.y0,
          width: cropW,
          height: cropH,
        );
        infSize = ModnetModelSpec.computeInferenceSize(cropW, cropH);
        final infImg = img.copyResize(
          cropped,
          width: infSize.width,
          height: infSize.height,
          interpolation: img.Interpolation.linear,
        );
        final rawCropAlpha = _runModnetWithOptionalTta(
          infImg: infImg,
          sessionAddress: request.sessionAddress,
          gamma: aiGamma,
          enableFlipTta: request.config.enableFlipTta,
        );
        AlphaRefinementService.removeDisconnectedIslands(
          rawCropAlpha,
          infSize.width,
          infSize.height,
        );
        workingModnetAlpha = _placeCropAlphaInWorkingFrame(
          cropAlpha: rawCropAlpha,
          infWidth: infSize.width,
          infHeight: infSize.height,
          cropRect: cropRect,
          origW: origW,
          origH: origH,
          refW: refSize.width,
          refH: refSize.height,
        );
      } else {
        infSize = ModnetModelSpec.computeInferenceSize(origW, origH);
        final infImg = img.copyResize(
          workingOrig,
          width: infSize.width,
          height: infSize.height,
          interpolation: img.Interpolation.linear,
        );
        final rawAlpha = _runModnetWithOptionalTta(
          infImg: infImg,
          sessionAddress: request.sessionAddress,
          gamma: aiGamma,
          enableFlipTta: request.config.enableFlipTta,
        );
        AlphaRefinementService.removeDisconnectedIslands(
          rawAlpha,
          infSize.width,
          infSize.height,
        );
        workingModnetAlpha = AlphaRefinementService.upsampleBicubic(
          rawAlpha,
          infSize.width,
          infSize.height,
          refSize.width,
          refSize.height,
        );
      }
      infWatch.stop();

      // 3. Apply Body-Safe Dual-Zone Human Gate + Interior Rescue (or U2NetP object
      //    fallback), prune floating outdoor fragments, then refine hair & edges.
      emitProgress(ProcessingStage.refiningEdges, 0.62);
      final refineWatch = Stopwatch()..start();
      if (hasHuman) {
        AlphaRefinementService.applyHumanBodyRescueAndDualZoneGate(
          modnetAlpha: workingModnetAlpha,
          humanSegWorking: ppWorking!,
          width: refSize.width,
          height: refSize.height,
        );
      } else if (u2pWorking != null) {
        AlphaRefinementService.applySemanticSpatialGate(
          modnetAlpha: workingModnetAlpha,
          u2pAlphaWorking: u2pWorking,
          width: refSize.width,
          height: refSize.height,
        );
      }
      AlphaRefinementService.removeDisconnectedIslands(
        workingModnetAlpha,
        refSize.width,
        refSize.height,
        threshold: 0.16,
        minRelativeArea: 0.015,
      );

      final guideImg = (refSize.width == origW && refSize.height == origH)
          ? workingOrig
          : img.copyResize(
              workingOrig,
              width: refSize.width,
              height: refSize.height,
              interpolation: img.Interpolation.linear,
            );

      const refinementService = AlphaRefinementService();
      final maps = refinementService.computeRefinementMaps(
        rawAlpha: workingModnetAlpha,
        infWidth: refSize.width,
        infHeight: refSize.height,
        guideImage: guideImg,
        config: request.config,
        preUpsampledAlpha: workingModnetAlpha,
      );
      refineWatch.stop();

      // 5. Apply refined alpha & dehalo directly to FULL-RESOLUTION original RGB.
      emitProgress(ProcessingStage.compositingFullRes, 0.80);
      final compWatch = Stopwatch()..start();
      final fullResRgba = _compositeFullResolution(
        source: workingOrig,
        maps: maps,
      );
      workingOrig = null; // Release original buffer before PNG compression.

      if (iccProfile != null) {
        fullResRgba.iccProfile = iccProfile;
      }
      if (preservedTextData.isNotEmpty) {
        fullResRgba.textData = preservedTextData;
      }

      // Generate lightweight cutout preview matching originalPreviewBytes dimensions.
      final cutoutPreviewImg = (previewSize.width == origW &&
              previewSize.height == origH)
          ? fullResRgba
          : img.copyResize(
              fullResRgba,
              width: previewSize.width,
              height: previewSize.height,
              interpolation: img.Interpolation.linear,
            );
      final cutoutPreviewBytes = Uint8List.fromList(
        img.PngEncoder(filter: img.PngFilter.sub, level: 3)
            .encode(cutoutPreviewImg),
      );

      // 6. Encode full-resolution lossless transparent PNG and write to disk.
      emitProgress(ProcessingStage.encodingPng, 0.92);
      final encoder = img.PngEncoder(
        filter: img.PngFilter.sub,
        level: 4,
      );
      final fullPngBytes = encoder.encode(fullResRgba);
      final outFile = File(request.outputPngPath);
      await outFile.parent.create(recursive: true);
      await outFile.writeAsBytes(fullPngBytes, flush: true);
      compWatch.stop();
      totalWatch.stop();

      final metrics = MattingMetrics(
        originalWidth: origW,
        originalHeight: origH,
        inferenceWidth: infSize.width,
        inferenceHeight: infSize.height,
        refinementWidth: refSize.width,
        refinementHeight: refSize.height,
        decodeMs: decodeWatch.elapsedMilliseconds,
        inferenceMs: infWatch.elapsedMilliseconds,
        refinementMs: refineWatch.elapsedMilliseconds,
        compositingAndEncodeMs: compWatch.elapsedMilliseconds,
        totalMs: totalWatch.elapsedMilliseconds,
        executionProvider: request.executionProvider,
        outputPngBytesLength: fullPngBytes.length,
        exifOrientationApplied: origOrientation,
        iccProfilePreserved: iccProfile != null,
      );

      sendPort.send({
        'type': 'done',
        'result': BackgroundRemovalResult(
          sourcePath: request.sourcePath,
          outputPngPath: request.outputPngPath,
          originalPreviewBytes: originalPreviewBytes,
          cutoutPreviewBytes: cutoutPreviewBytes,
          metrics: metrics,
        ),
      });
    } on OutOfMemoryError catch (e) {
      sendPort.send({
        'type': 'error',
        'isOom': true,
        'message':
            'Device memory limit exceeded while processing this high-resolution image. '
            'Close background apps and try again.',
        'cause': e.toString(),
      });
    } catch (e) {
      sendPort.send({
        'type': 'error',
        'isOom': e.toString().toLowerCase().contains('out of memory'),
        'message': e is ImageProcessingException || e is ModnetInferenceException
            ? e.toString()
            : 'Background removal failed: $e',
        'cause': e.toString(),
      });
    }
  }

  /// Composites a full-resolution transparent PNG onto an opaque [argbColor]
  /// and writes the resulting PNG to [outputPath].
  static Future<String> compositeWithSolidColor({
    required String transparentPngPath,
    required String outputPath,
    required int argbColor,
  }) async {
    final bytes = await File(transparentPngPath).readAsBytes();
    final image = img.decodePng(bytes);
    if (image == null) {
      throw const ImageProcessingException(
        'Failed to decode processed PNG for solid color export.',
      );
    }

    final bgR = (argbColor >> 16) & 0xFF;
    final bgG = (argbColor >> 8) & 0xFF;
    final bgB = argbColor & 0xFF;

    final data = image.data;
    if (data is img.ImageDataUint8 && image.numChannels == 4) {
      final buf = data.data;
      for (var i = 0; i < buf.length; i += 4) {
        final a = buf[i + 3];
        if (a == 0) {
          buf[i] = bgR;
          buf[i + 1] = bgG;
          buf[i + 2] = bgB;
          buf[i + 3] = 255;
        } else if (a < 255) {
          final fa = a / 255.0;
          final inv = 1.0 - fa;
          buf[i] = (buf[i] * fa + bgR * inv + 0.5).toInt().clamp(0, 255);
          buf[i + 1] = (buf[i + 1] * fa + bgG * inv + 0.5).toInt().clamp(0, 255);
          buf[i + 2] = (buf[i + 2] * fa + bgB * inv + 0.5).toInt().clamp(0, 255);
          buf[i + 3] = 255;
        }
      }
    } else {
      for (var y = 0; y < image.height; y++) {
        for (var x = 0; x < image.width; x++) {
          final px = image.getPixel(x, y);
          final fa = px.aNormalized.toDouble();
          final inv = 1.0 - fa;
          image.setPixelRgba(
            x,
            y,
            (px.r * fa + bgR * inv + 0.5).toInt().clamp(0, 255),
            (px.g * fa + bgG * inv + 0.5).toInt().clamp(0, 255),
            (px.b * fa + bgB * inv + 0.5).toInt().clamp(0, 255),
            255,
          );
        }
      }
    }

    final encoded = img.PngEncoder(filter: img.PngFilter.sub, level: 4)
        .encode(image);
    final outFile = File(outputPath);
    await outFile.writeAsBytes(encoded, flush: true);
    return outFile.path;
  }

  /// Returns a padded subject bounding box in original pixel coordinates when
  /// the semantic mask detects the foreground occupies < 48% of the frame area.
  static ({int x0, int y0, int x1, int y1})? _computeSubjectCropRect({
    required Float32List mask,
    required int maskSize,
    required int origW,
    required int origH,
    double threshold = 0.16,
  }) {
    var minX = maskSize;
    var minY = maskSize;
    var maxX = -1;
    var maxY = -1;
    for (var y = 0; y < maskSize; y++) {
      final row = y * maskSize;
      for (var x = 0; x < maskSize; x++) {
        if (mask[row + x] >= threshold) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX <= minX || maxY <= minY) return null;

    final areaRatio =
        ((maxX - minX + 1) * (maxY - minY + 1)) / (maskSize * maskSize);
    if (areaRatio >= 0.48) return null;

    final sx0 = (minX * origW / maskSize).floor();
    final sx1 = ((maxX + 1) * origW / maskSize).ceil();
    final sy0 = (minY * origH / maskSize).floor();
    final sy1 = ((maxY + 1) * origH / maskSize).ceil();

    final bw = sx1 - sx0;
    final bh = sy1 - sy0;
    if (bw < 120 || bh < 120) return null;

    final padX = (bw * 0.24).round();
    final padY = (bh * 0.24).round();
    final cx0 = math.max(0, sx0 - padX);
    final cy0 = math.max(0, sy0 - padY);
    final cx1 = math.min(origW, sx1 + padX);
    final cy1 = math.min(origH, sy1 + padY);
    if ((cx1 - cx0) < 160 || (cy1 - cy0) < 160) return null;
    return (x0: cx0, y0: cy0, x1: cx1, y1: cy1);
  }

  static Float32List _placeCropAlphaInWorkingFrame({
    required Float32List cropAlpha,
    required int infWidth,
    required int infHeight,
    required ({int x0, int y0, int x1, int y1}) cropRect,
    required int origW,
    required int origH,
    required int refW,
    required int refH,
  }) {
    final fullWorking = Float32List(refW * refH);
    final rx0 = (cropRect.x0 * refW / origW).floor().clamp(0, refW - 1);
    final ry0 = (cropRect.y0 * refH / origH).floor().clamp(0, refH - 1);
    final rx1 = (cropRect.x1 * refW / origW).ceil().clamp(rx0 + 1, refW);
    final ry1 = (cropRect.y1 * refH / origH).ceil().clamp(ry0 + 1, refH);
    final rwCrop = rx1 - rx0;
    final rhCrop = ry1 - ry0;

    final upsampled = AlphaRefinementService.upsampleBicubic(
      cropAlpha,
      infWidth,
      infHeight,
      rwCrop,
      rhCrop,
    );
    for (var y = 0; y < rhCrop; y++) {
      final dstRow = (ry0 + y) * refW;
      final srcRow = y * rwCrop;
      for (var x = 0; x < rwCrop; x++) {
        fullWorking[dstRow + rx0 + x] = upsampled[srcRow + x];
      }
    }
    return fullWorking;
  }

  /// Measures average image luminance on the resized inference preview and
  /// returns a shadow-lift gamma (`< 1.0`) for dark/low-light photos.
  static double _computeLowLightGamma(img.Image smallImg) {
    final data = smallImg.data;
    double sumLuma = 0.0;
    final count = smallImg.width * smallImg.height;
    if (count == 0) return 1.0;

    const inv255 = 1.0 / 255.0;
    if (data is img.ImageDataUint8 &&
        (smallImg.numChannels == 3 || smallImg.numChannels == 4)) {
      final bytes = data.data;
      final ch = smallImg.numChannels;
      var sIdx = 0;
      for (var i = 0; i < count; i++) {
        sumLuma +=
            (0.299 * bytes[sIdx] + 0.587 * bytes[sIdx + 1] + 0.114 * bytes[sIdx + 2]) *
                inv255;
        sIdx += ch;
      }
    } else {
      for (var y = 0; y < smallImg.height; y++) {
        for (var x = 0; x < smallImg.width; x++) {
          final px = smallImg.getPixel(x, y);
          sumLuma += 0.299 * px.rNormalized +
              0.587 * px.gNormalized +
              0.114 * px.bNormalized;
        }
      }
    }

    final meanLuma = sumLuma / count;
    if (meanLuma < 0.16) return 0.65;
    if (meanLuma < 0.28) return 0.78;
    return 1.0;
  }

  /// Runs MODNet inference with optional Horizontal-Flip Test-Time Augmentation
  /// and disagreement-aware fusion to suppress asymmetric background artifacts.
  static Float32List _runModnetWithOptionalTta({
    required img.Image infImg,
    required int sessionAddress,
    required double gamma,
    required bool enableFlipTta,
  }) {
    final w = infImg.width;
    final h = infImg.height;

    Float32List? nchw1 = _imageToModnetNchw(infImg, gamma: gamma);
    final a1 = ModnetService.runInferenceSync(
      sessionAddress: sessionAddress,
      nchwInput: nchw1,
      width: w,
      height: h,
    );
    nchw1 = null;

    if (!enableFlipTta) return a1;

    Float32List? nchwFlip = _imageToModnetNchw(
      infImg,
      gamma: gamma,
      horizontalFlip: true,
    );
    final a2Flipped = ModnetService.runInferenceSync(
      sessionAddress: sessionAddress,
      nchwInput: nchwFlip,
      width: w,
      height: h,
    );
    nchwFlip = null;

    final fused = Float32List(w * h);
    for (var y = 0; y < h; y++) {
      final row = y * w;
      for (var x = 0; x < w; x++) {
        final v1 = a1[row + x];
        final v2 = a2Flipped[row + (w - 1 - x)];
        final diff = (v1 - v2).abs();
        final avg = 0.5 * (v1 + v2);
        final cons = v1 < v2 ? v1 : v2;
        final disagreeW = ((diff - 0.12) / 0.35).clamp(0.0, 1.0);
        fused[row + x] = avg * (1.0 - 0.55 * disagreeW) + cons * (0.55 * disagreeW);
      }
    }
    return fused;
  }

  /// Runs PP-HumanSeg inference on [ppImg] (`192 x 192`) with optional
  /// Horizontal-Flip TTA averaging (~15ms total CPU).
  static Float32List _runPPHumanSegWithOptionalTta({
    required img.Image ppImg,
    required int sessionAddress,
    required double gamma,
    required bool enableFlipTta,
  }) {
    const s = PPHumanSegModelSpec.inputSize;
    Float32List? nchw1 = _imageToModnetNchw(ppImg, gamma: gamma);
    final p1 = ModnetService.runPPHumanSegSync(
      sessionAddress: sessionAddress,
      nchwInput: nchw1,
    );
    nchw1 = null;

    if (!enableFlipTta) return p1;

    Float32List? nchwFlip = _imageToModnetNchw(
      ppImg,
      gamma: gamma,
      horizontalFlip: true,
    );
    final p2Flipped = ModnetService.runPPHumanSegSync(
      sessionAddress: sessionAddress,
      nchwInput: nchwFlip,
    );
    nchwFlip = null;

    final fused = Float32List(s * s);
    for (var y = 0; y < s; y++) {
      final row = y * s;
      for (var x = 0; x < s; x++) {
        fused[row + x] = 0.5 * (p1[row + x] + p2Flipped[row + (s - 1 - x)]);
      }
    }
    return fused;
  }

  /// Converts a `320 x 320` image into ImageNet-normalized NCHW `[1, 3, 320, 320]`.
  static Float32List _imageToU2NetPNchw(
    img.Image image, {
    double gamma = 1.0,
  }) {
    final w = image.width;
    final h = image.height;
    final planeSize = w * h;
    final tensor = Float32List(3 * planeSize);
    final rOffset = 0;
    final gOffset = planeSize;
    final bOffset = planeSize * 2;

    const inv255 = 1.0 / 255.0;
    final useLut = (gamma - 1.0).abs() > 0.01;
    final Float32List? lut = useLut
        ? Float32List.fromList(
            List<double>.generate(
              256,
              (v) => math.pow(v * inv255, gamma).toDouble(),
            ),
          )
        : null;

    final meanR = U2NetPModelSpec.imageMean[0];
    final meanG = U2NetPModelSpec.imageMean[1];
    final meanB = U2NetPModelSpec.imageMean[2];
    final invStdR = 1.0 / U2NetPModelSpec.imageStd[0];
    final invStdG = 1.0 / U2NetPModelSpec.imageStd[1];
    final invStdB = 1.0 / U2NetPModelSpec.imageStd[2];

    final rawData = image.data;
    if (rawData is img.ImageDataUint8 &&
        (image.numChannels == 3 || image.numChannels == 4)) {
      final bytes = rawData.data;
      final ch = image.numChannels;
      var srcIdx = 0;
      for (var i = 0; i < planeSize; i++) {
        final r = lut != null ? lut[bytes[srcIdx]] : bytes[srcIdx] * inv255;
        final g =
            lut != null ? lut[bytes[srcIdx + 1]] : bytes[srcIdx + 1] * inv255;
        final b =
            lut != null ? lut[bytes[srcIdx + 2]] : bytes[srcIdx + 2] * inv255;
        tensor[rOffset + i] = (r - meanR) * invStdR;
        tensor[gOffset + i] = (g - meanG) * invStdG;
        tensor[bOffset + i] = (b - meanB) * invStdB;
        srcIdx += ch;
      }
      return tensor;
    }

    var i = 0;
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        final px = image.getPixel(x, y);
        final r = useLut
            ? math.pow(px.rNormalized.clamp(0.0, 1.0), gamma).toDouble()
            : px.rNormalized.toDouble();
        final g = useLut
            ? math.pow(px.gNormalized.clamp(0.0, 1.0), gamma).toDouble()
            : px.gNormalized.toDouble();
        final b = useLut
            ? math.pow(px.bNormalized.clamp(0.0, 1.0), gamma).toDouble()
            : px.bNormalized.toDouble();
        tensor[rOffset + i] = (r - meanR) * invStdR;
        tensor[gOffset + i] = (g - meanG) * invStdG;
        tensor[bOffset + i] = (b - meanB) * invStdB;
        i++;
      }
    }
    return tensor;
  }

  static ({int width, int height}) _computeScaledSize(
    int origW,
    int origH,
    int maxDim,
  ) {
    final longEdge = math.max(origW, origH);
    if (longEdge <= maxDim) {
      return (width: origW, height: origH);
    }
    final scale = maxDim / longEdge;
    return (
      width: math.max(1, (origW * scale).round()),
      height: math.max(1, (origH * scale).round()),
    );
  }

  /// Converts an RGB/RGBA `img.Image` into NCHW `[1, 3, H, W]` `Float32List`
  /// normalized with `mean = [0.5, 0.5, 0.5]`, `std = [0.5, 0.5, 0.5]`.
  static Float32List _imageToModnetNchw(
    img.Image image, {
    double gamma = 1.0,
    bool horizontalFlip = false,
  }) {
    final w = image.width;
    final h = image.height;
    final planeSize = w * h;
    final tensor = Float32List(3 * planeSize);
    final rOffset = 0;
    final gOffset = planeSize;
    final bOffset = planeSize * 2;
    const invHalf = 1.0 / 127.5;
    const inv255 = 1.0 / 255.0;

    final useLut = (gamma - 1.0).abs() > 0.01;
    final Float32List? lut = useLut
        ? Float32List.fromList(
            List<double>.generate(
              256,
              (v) => math.pow(v * inv255, gamma).toDouble() * 2.0 - 1.0,
            ),
          )
        : null;

    final rawData = image.data;
    if (rawData is img.ImageDataUint8 &&
        (image.numChannels == 3 || image.numChannels == 4)) {
      final bytes = rawData.data;
      final ch = image.numChannels;
      for (var y = 0; y < h; y++) {
        final dstRow = y * w;
        final srcRow = y * w * ch;
        for (var x = 0; x < w; x++) {
          final sx = horizontalFlip ? (w - 1 - x) : x;
          final sIdx = srcRow + sx * ch;
          final dIdx = dstRow + x;
          if (lut != null) {
            tensor[rOffset + dIdx] = lut[bytes[sIdx]];
            tensor[gOffset + dIdx] = lut[bytes[sIdx + 1]];
            tensor[bOffset + dIdx] = lut[bytes[sIdx + 2]];
          } else {
            tensor[rOffset + dIdx] = bytes[sIdx] * invHalf - 1.0;
            tensor[gOffset + dIdx] = bytes[sIdx + 1] * invHalf - 1.0;
            tensor[bOffset + dIdx] = bytes[sIdx + 2] * invHalf - 1.0;
          }
        }
      }
      return tensor;
    }

    for (var y = 0; y < h; y++) {
      final dstRow = y * w;
      for (var x = 0; x < w; x++) {
        final sx = horizontalFlip ? (w - 1 - x) : x;
        final px = image.getPixel(sx, y);
        final dIdx = dstRow + x;
        if (useLut) {
          tensor[rOffset + dIdx] =
              math.pow(px.rNormalized.clamp(0.0, 1.0), gamma).toDouble() * 2.0 -
                  1.0;
          tensor[gOffset + dIdx] =
              math.pow(px.gNormalized.clamp(0.0, 1.0), gamma).toDouble() * 2.0 -
                  1.0;
          tensor[bOffset + dIdx] =
              math.pow(px.bNormalized.clamp(0.0, 1.0), gamma).toDouble() * 2.0 -
                  1.0;
        } else {
          tensor[rOffset + dIdx] = px.rNormalized * 2.0 - 1.0;
          tensor[gOffset + dIdx] = px.gNormalized * 2.0 - 1.0;
          tensor[bOffset + dIdx] = px.bNormalized * 2.0 - 1.0;
        }
      }
    }
    return tensor;
  }

  /// Evaluates Fast Guided Filter & Foreground Color Decontamination on the fly
  /// at full original resolution `(origW x origH)`.
  ///
  /// When [source] is already 4-channel `uint8`, updates its RGBA buffer in place
  /// to keep memory usage strictly minimal on 24MP/48MP photos.
  static img.Image _compositeFullResolution({
    required img.Image source,
    required AlphaRefinementMaps maps,
  }) {
    final origW = source.width;
    final origH = source.height;
    final refW = maps.width;
    final refH = maps.height;
    final cfg = maps.config;

    // Precompute per-column bilinear lookup coordinates into working maps.
    final x0Lut = Int32List(origW);
    final x1Lut = Int32List(origW);
    final fxLut = Float32List(origW);
    final scaleX = refW / origW;
    final maxRefX = refW - 1;
    for (var x = 0; x < origW; x++) {
      final sx = ((x + 0.5) * scaleX - 0.5).clamp(0.0, maxRefX.toDouble());
      final x0 = sx.floor();
      x0Lut[x] = x0;
      x1Lut[x] = x0 < maxRefX ? x0 + 1 : maxRefX;
      fxLut[x] = sx - x0;
    }

    final scaleY = refH / origH;
    final maxRefY = refH - 1;

    final refinedAlpha = maps.refinedAlpha;
    final meanAr = maps.meanAr;
    final meanAg = maps.meanAg;
    final meanAb = maps.meanAb;
    final meanB = maps.meanB;
    final fgR = maps.fgR;
    final fgG = maps.fgG;
    final fgB = maps.fgB;
    final bgR = maps.bgR;
    final bgG = maps.bgG;
    final bgB = maps.bgB;
    final fbAvail = maps.fbAvailability;

    final srcData = source.data;
    final bool isUint8Fast = srcData is img.ImageDataUint8 &&
        (source.numChannels == 3 || source.numChannels == 4);

    if (isUint8Fast) {
      final srcBytes = srcData.data;
      final srcChannels = source.numChannels;
      final bool inPlace = srcChannels == 4;
      final Uint8List outBytes =
          inPlace ? srcBytes : Uint8List(origW * origH * 4);
      const inv255 = 1.0 / 255.0;

      var srcIdx = 0;
      var dstIdx = 0;

      for (var y = 0; y < origH; y++) {
        final sy = ((y + 0.5) * scaleY - 0.5).clamp(0.0, maxRefY.toDouble());
        final y0 = sy.floor();
        final y1 = y0 < maxRefY ? y0 + 1 : maxRefY;
        final fy = sy - y0;
        final invFy = 1.0 - fy;
        final row0 = y0 * refW;
        final row1 = y1 * refW;

        for (var x = 0; x < origW; x++) {
          final rByte = srcBytes[srcIdx];
          final gByte = srcBytes[srcIdx + 1];
          final bByte = srcBytes[srcIdx + 2];
          final rNorm = rByte * inv255;
          final gNorm = gByte * inv255;
          final bNorm = bByte * inv255;

          final x0 = x0Lut[x];
          final x1 = x1Lut[x];
          final fx = fxLut[x];
          final invFx = 1.0 - fx;

          final w00 = invFx * invFy;
          final w10 = fx * invFy;
          final w01 = invFx * fy;
          final w11 = fx * fy;

          final i00 = row0 + x0;
          final i10 = row0 + x1;
          final i01 = row1 + x0;
          final i11 = row1 + x1;

          final p = refinedAlpha[i00] * w00 +
              refinedAlpha[i10] * w10 +
              refinedAlpha[i01] * w01 +
              refinedAlpha[i11] * w11;

          double alpha;
          if (p <= 0.004) {
            alpha = 0.0;
          } else if (p >= 0.996) {
            alpha = 1.0;
          } else {
            // Evaluate 3-channel RGB Guided Filter directly at full resolution.
            final ar = meanAr[i00] * w00 +
                meanAr[i10] * w10 +
                meanAr[i01] * w01 +
                meanAr[i11] * w11;
            final ag = meanAg[i00] * w00 +
                meanAg[i10] * w10 +
                meanAg[i01] * w01 +
                meanAg[i11] * w11;
            final ab = meanAb[i00] * w00 +
                meanAb[i10] * w10 +
                meanAb[i01] * w01 +
                meanAb[i11] * w11;
            final b = meanB[i00] * w00 +
                meanB[i10] * w10 +
                meanB[i01] * w01 +
                meanB[i11] * w11;
            final q = (ar * rNorm + ag * gNorm + ab * bNorm + b).clamp(0.0, 1.0);
            final dist = (p - 0.5).abs() / 0.48;
            final ew = dist >= 1.0 ? 0.0 : (1.0 - dist * dist);
            final wFull = 0.25 * ew;
            alpha = (p * (1.0 - wFull) + q * wFull).clamp(0.0, 1.0);
          }

          int outR = rByte;
          int outG = gByte;
          int outB = bByte;

          // Color unmixing + thin-strand foreground restoration along edges.
          if (alpha > 0.01 && alpha < 0.97 && cfg.dehaloStrength > 0.0) {
            final avail = fbAvail[i00] * w00 +
                fbAvail[i10] * w10 +
                fbAvail[i01] * w01 +
                fbAvail[i11] * w11;
            if (avail > 0.01) {
              final estBgR = bgR[i00] * w00 +
                  bgR[i10] * w10 +
                  bgR[i01] * w01 +
                  bgR[i11] * w11;
              final estBgG = bgG[i00] * w00 +
                  bgG[i10] * w10 +
                  bgG[i01] * w01 +
                  bgG[i11] * w11;
              final estBgB = bgB[i00] * w00 +
                  bgB[i10] * w10 +
                  bgB[i01] * w01 +
                  bgB[i11] * w11;

              final estFgR = fgR[i00] * w00 +
                  fgR[i10] * w10 +
                  fgR[i01] * w01 +
                  fgR[i11] * w11;
              final estFgG = fgG[i00] * w00 +
                  fgG[i10] * w10 +
                  fgG[i01] * w01 +
                  fgG[i11] * w11;
              final estFgB = fgB[i00] * w00 +
                  fgB[i10] * w10 +
                  fgB[i01] * w01 +
                  fgB[i11] * w11;

              final invA = 1.0 / (alpha > 0.14 ? alpha : 0.14);
              final oneMinusA = 1.0 - alpha;
              final unmixR =
                  ((rNorm - oneMinusA * estBgR) * invA).clamp(0.0, 1.0);
              final unmixG =
                  ((gNorm - oneMinusA * estBgG) * invA).clamp(0.0, 1.0);
              final unmixB =
                  ((bNorm - oneMinusA * estBgB) * invA).clamp(0.0, 1.0);

              final fgMix =
                  ((0.38 - alpha) / 0.38).clamp(0.0, 1.0) * 0.58;
              final cleanR = unmixR + (estFgR - unmixR) * fgMix;
              final cleanG = unmixG + (estFgG - unmixG) * fgMix;
              final cleanB = unmixB + (estFgB - unmixB) * fgMix;

              final dehaloW = avail *
                  ((0.97 - alpha) / 0.16).clamp(0.0, 1.0) *
                  (alpha / 0.04).clamp(0.0, 1.0) *
                  cfg.dehaloStrength;

              outR = ((rNorm + (cleanR - rNorm) * dehaloW) * 255.0 + 0.5)
                  .toInt()
                  .clamp(0, 255);
              outG = ((gNorm + (cleanG - gNorm) * dehaloW) * 255.0 + 0.5)
                  .toInt()
                  .clamp(0, 255);
              outB = ((bNorm + (cleanB - bNorm) * dehaloW) * 255.0 + 0.5)
                  .toInt()
                  .clamp(0, 255);
            }
          }

          outBytes[dstIdx] = outR;
          outBytes[dstIdx + 1] = outG;
          outBytes[dstIdx + 2] = outB;
          outBytes[dstIdx + 3] = (alpha * 255.0 + 0.5).toInt().clamp(0, 255);

          srcIdx += srcChannels;
          dstIdx += 4;
        }
      }

      if (inPlace) {
        return source;
      }
      return img.Image.fromBytes(
        width: origW,
        height: origH,
        bytes: outBytes.buffer,
        numChannels: 4,
        order: img.ChannelOrder.rgba,
      );
    }

    // Fallback for grayscale or 16-bit images.
    final outBytes = Uint8List(origW * origH * 4);
    var dstIdx = 0;
    for (var y = 0; y < origH; y++) {
      final sy = ((y + 0.5) * scaleY - 0.5).clamp(0.0, maxRefY.toDouble());
      final y0 = sy.floor();
      final y1 = y0 < maxRefY ? y0 + 1 : maxRefY;
      final fy = sy - y0;
      final invFy = 1.0 - fy;
      final row0 = y0 * refW;
      final row1 = y1 * refW;

      for (var x = 0; x < origW; x++) {
        final px = source.getPixel(x, y);
        final rNorm = px.rNormalized.toDouble();
        final gNorm = px.gNormalized.toDouble();
        final bNorm = px.bNormalized.toDouble();

        final x0 = x0Lut[x];
        final x1 = x1Lut[x];
        final fx = fxLut[x];
        final invFx = 1.0 - fx;

        final w00 = invFx * invFy;
        final w10 = fx * invFy;
        final w01 = invFx * fy;
        final w11 = fx * fy;

        final i00 = row0 + x0;
        final i10 = row0 + x1;
        final i01 = row1 + x0;
        final i11 = row1 + x1;

        final alpha = (refinedAlpha[i00] * w00 +
                refinedAlpha[i10] * w10 +
                refinedAlpha[i01] * w01 +
                refinedAlpha[i11] * w11)
            .clamp(0.0, 1.0);

        outBytes[dstIdx] = (rNorm * 255.0 + 0.5).toInt().clamp(0, 255);
        outBytes[dstIdx + 1] = (gNorm * 255.0 + 0.5).toInt().clamp(0, 255);
        outBytes[dstIdx + 2] = (bNorm * 255.0 + 0.5).toInt().clamp(0, 255);
        outBytes[dstIdx + 3] = (alpha * 255.0 + 0.5).toInt().clamp(0, 255);
        dstIdx += 4;
      }
    }

    return img.Image.fromBytes(
      width: origW,
      height: origH,
      bytes: outBytes.buffer,
      numChannels: 4,
      order: img.ChannelOrder.rgba,
    );
  }

  /// Preserves key EXIF camera/date metadata as standard PNG tEXt chunks
  /// after orientation has been baked upright.
  static Map<String, String> _buildPreservedTextMetadata(img.Image image) {
    final text = <String, String>{...?image.textData};
    text['Software'] = 'Offline AI Matting (MODNet)';

    final make = image.exif.imageIfd.make;
    if (make != null && make.trim().isNotEmpty) {
      text['CameraMake'] = make.trim();
    }
    final model = image.exif.imageIfd.model;
    if (model != null && model.trim().isNotEmpty) {
      text['CameraModel'] = model.trim();
    }
    final dateTime = image.exif.exifIfd['DateTimeOriginal']?.toString() ??
        image.exif.imageIfd['DateTime']?.toString();
    if (dateTime != null && dateTime.trim().isNotEmpty) {
      text['CreationTime'] = dateTime.trim();
    }
    return text;
  }
}
