import 'dart:async';
import 'dart:io';
import 'dart:isolate';

import 'package:gal/gal.dart';
import 'package:path_provider/path_provider.dart';

import '../../domain/entities/background_removal_result.dart';
import '../../domain/repositories/background_removal_repository.dart';
import '../models/alpha_refinement_config.dart';
import '../services/image_processing_service.dart';
import '../services/modnet_service.dart';

/// Production implementation of [BackgroundRemovalRepository] coordinating the
/// cached MODNet session, background worker isolates, and gallery export.
class BackgroundRemovalRepositoryImpl implements BackgroundRemovalRepository {
  BackgroundRemovalRepositoryImpl({required this.modnetService});

  final ModnetService modnetService;

  @override
  Future<void> initializeModel() => modnetService.initialize();

  @override
  Future<BackgroundRemovalResult> removeBackground(
    String imagePath, {
    AlphaRefinementConfig refinementConfig = const AlphaRefinementConfig(),
    void Function(ProcessingStage stage, double progress)? onProgress,
  }) async {
    onProgress?.call(
      ProcessingStage.initializingModel,
      ProcessingStage.initializingModel.defaultProgress,
    );
    await modnetService.initialize();

    final tempDir = await getTemporaryDirectory();
    final timestamp = DateTime.now().millisecondsSinceEpoch;
    final outputPngPath = '${tempDir.path}/cutouts/cutout_$timestamp.png';

    final receivePort = ReceivePort();
    final completer = Completer<BackgroundRemovalResult>();

    final subscription = receivePort.listen((message) {
      if (message is! Map) return;
      final type = message['type'] as String?;
      if (type == 'progress') {
        final stageIdx = message['stage'] as int;
        final progress = (message['progress'] as num).toDouble();
        onProgress?.call(ProcessingStage.values[stageIdx], progress);
      } else if (type == 'done') {
        if (!completer.isCompleted) {
          completer.complete(message['result'] as BackgroundRemovalResult);
        }
      } else if (type == 'error') {
        if (!completer.isCompleted) {
          final isOom = message['isOom'] as bool? ?? false;
          final msg = message['message'] as String? ?? 'Unknown error';
          completer.completeError(
            ImageProcessingException(msg, isOutOfMemory: isOom),
          );
        }
      }
    });

    final request = IsolateProcessingRequest(
      sourcePath: imagePath,
      outputPngPath: outputPngPath,
      sessionAddress: modnetService.sessionAddress,
      ppHumanSegSessionAddress: modnetService.ppHumanSegSessionAddress,
      u2netpSessionAddress: modnetService.u2netpSessionAddress,
      executionProvider: modnetService.executionProvider,
      config: refinementConfig,
      sendPort: receivePort.sendPort,
    );

    Isolate? worker;
    try {
      worker = await Isolate.spawn(
        ImageProcessingService.processInIsolate,
        request,
        debugName: 'ModnetBackgroundRemovalWorker',
      );
      final result = await completer.future;
      onProgress?.call(ProcessingStage.completed, 1.0);
      return result;
    } finally {
      await subscription.cancel();
      receivePort.close();
      worker?.kill(priority: Isolate.beforeNextEvent);
    }
  }

  @override
  Future<void> saveResultToGallery(String pngFilePath) async {
    final file = File(pngFilePath);
    if (!await file.exists()) {
      throw const ImageProcessingException(
        'Processed PNG file is missing. Please run background removal again.',
      );
    }

    final hasPermission = await Gal.hasPermission(toAlbum: true);
    if (!hasPermission) {
      final granted = await Gal.requestPermission(toAlbum: true);
      if (!granted) {
        throw const ImageProcessingException(
          'Photo library permission is required to save PNG images.',
        );
      }
    }

    await Gal.putImage(pngFilePath, album: 'AI Cutouts');
  }

  @override
  Future<String> exportWithSolidBackground({
    required String transparentPngPath,
    required int argbColor,
  }) async {
    final tempDir = await getTemporaryDirectory();
    final timestamp = DateTime.now().millisecondsSinceEpoch;
    final outputPath = '${tempDir.path}/cutouts/solid_$timestamp.png';

    return Isolate.run(
      () => ImageProcessingService.compositeWithSolidColor(
        transparentPngPath: transparentPngPath,
        outputPath: outputPath,
        argbColor: argbColor,
      ),
    );
  }

  @override
  Future<void> dispose() => modnetService.dispose();
}
