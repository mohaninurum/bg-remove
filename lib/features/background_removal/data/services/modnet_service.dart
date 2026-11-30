import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:onnxruntime_v2/onnxruntime_v2.dart';
import 'package:path_provider/path_provider.dart';

import '../models/modnet_model_spec.dart';
import '../models/pphumanseg_model_spec.dart';
import '../models/u2netp_model_spec.dart';

/// Exception thrown when ONNX Runtime initialization or inference fails.
class ModnetInferenceException implements Exception {
  const ModnetInferenceException(this.message, [this.cause]);

  final String message;
  final Object? cause;

  @override
  String toString() => 'ModnetInferenceException: $message';
}

/// Manages the lifecycle of the cached Triple-AI ONNX Runtime sessions:
/// - `MODNet` (`modnet.onnx`) for fine hair/edge portrait matting
/// - `PP-HumanSeg` (`pphumanseg.onnx`) for ultra-fast outdoor human silhouette
///   gating & interior body protection
/// - `U2NetP` (`u2netp.onnx`) for non-human object fallback gating
///
/// Models are copied to app-private storage once and loaded via
/// `OrtSession.fromFile` with independent `OrtSessionOptions` instances.
class ModnetService {
  OrtSession? _modnetSession;
  OrtSession? _ppHumanSegSession;
  OrtSession? _u2netpSession;
  OrtSessionOptions? _modnetOptions;
  OrtSessionOptions? _ppHumanSegOptions;
  OrtSessionOptions? _u2netpOptions;
  Completer<void>? _initCompleter;
  String _executionProvider = 'CPU';
  bool _envInitialized = false;

  bool get isInitialized => _modnetSession != null;
  String get executionProvider => _executionProvider;

  int get sessionAddress {
    final session = _modnetSession;
    if (session == null) {
      throw const ModnetInferenceException(
        'MODNet session is not initialized.',
      );
    }
    return session.address;
  }

  /// Nullable so if the optional PP-HumanSeg gate is unavailable, background
  /// removal falls back gracefully to U2NetP / MODNet.
  int? get ppHumanSegSessionAddress => _ppHumanSegSession?.address;

  /// Nullable so if the optional U2NetP gate fails on constrained devices,
  /// background removal still runs cleanly with MODNet alone.
  int? get u2netpSessionAddress => _u2netpSession?.address;

  /// Initializes ONNX Runtime and loads AI models once.
  /// Concurrent calls await the same initialization future.
  Future<void> initialize() async {
    if (isInitialized) return;
    if (_initCompleter != null) {
      return _initCompleter!.future;
    }

    final completer = Completer<void>();
    _initCompleter = completer;

    try {
      if (!_envInitialized) {
        OrtEnv.instance.init(level: OrtLoggingLevel.warning);
        _envInitialized = true;
      }

      final modnetFile = await _ensureModelFileOnDisk(
        assetPath: ModnetModelSpec.assetPath,
        localFileName: ModnetModelSpec.localFileName,
      );

      final modnetOptions = _createSafeSessionOptions();
      final modnetSession = OrtSession.fromFile(modnetFile, modnetOptions);
      _verifySignature(
        session: modnetSession,
        expectedInput: ModnetModelSpec.inputName,
        expectedOutput: ModnetModelSpec.outputName,
        modelLabel: 'MODNet',
      );
      _modnetOptions = modnetOptions;
      _modnetSession = modnetSession;

      final ppLoaded = await _loadOptionalSession(
        assetPath: PPHumanSegModelSpec.assetPath,
        localFileName: PPHumanSegModelSpec.localFileName,
        expectedInput: PPHumanSegModelSpec.inputName,
        expectedOutput: PPHumanSegModelSpec.outputName,
        modelLabel: 'PPHumanSeg',
      );
      if (ppLoaded != null) {
        _ppHumanSegOptions = ppLoaded.$1;
        _ppHumanSegSession = ppLoaded.$2;
      }

      final u2pLoaded = await _loadOptionalSession(
        assetPath: U2NetPModelSpec.assetPath,
        localFileName: U2NetPModelSpec.localFileName,
        expectedInput: U2NetPModelSpec.inputName,
        expectedOutput: U2NetPModelSpec.outputName,
        modelLabel: 'U2NetP',
      );
      if (u2pLoaded != null) {
        _u2netpOptions = u2pLoaded.$1;
        _u2netpSession = u2pLoaded.$2;
      }

      completer.complete();
    } catch (e, st) {
      _initCompleter = null;
      completer.completeError(
        ModnetInferenceException('Failed to initialize AI models: $e', e),
        st,
      );
      rethrow;
    }
  }

  Future<(OrtSessionOptions, OrtSession)?> _loadOptionalSession({
    required String assetPath,
    required String localFileName,
    required String expectedInput,
    required String expectedOutput,
    required String modelLabel,
  }) async {
    try {
      final file = await _ensureModelFileOnDisk(
        assetPath: assetPath,
        localFileName: localFileName,
      );
      final options = _createSafeSessionOptions();
      final session = OrtSession.fromFile(file, options);
      _verifySignature(
        session: session,
        expectedInput: expectedInput,
        expectedOutput: expectedOutput,
        modelLabel: modelLabel,
      );
      return (options, session);
    } catch (_) {
      return null;
    }
  }

  OrtSessionOptions _createSafeSessionOptions() {
    final options = OrtSessionOptions();
    final cpuCores = Platform.numberOfProcessors;
    final intraThreads = cpuCores.clamp(2, 4);
    options.setIntraOpNumThreads(intraThreads);
    options.setInterOpNumThreads(1);
    options.setSessionExecutionMode(OrtSessionExecutionMode.ortSequential);
    options.setSessionGraphOptimizationLevel(
      GraphOptimizationLevel.ortEnableAll,
    );
    _executionProvider = _configureExecutionProvider(options, intraThreads);
    return options;
  }

  Future<File> _ensureModelFileOnDisk({
    required String assetPath,
    required String localFileName,
  }) async {
    final supportDir = await getApplicationSupportDirectory();
    final modelsDir = Directory('${supportDir.path}/models');
    if (!await modelsDir.exists()) {
      await modelsDir.create(recursive: true);
    }

    final targetFile = File('${modelsDir.path}/$localFileName');
    final assetData = await rootBundle.load(assetPath);
    final expectedLength = assetData.lengthInBytes;

    if (await targetFile.exists() &&
        await targetFile.length() == expectedLength) {
      return targetFile;
    }

    final tempFile = File('${targetFile.path}.tmp');
    final bytes = assetData.buffer.asUint8List(
      assetData.offsetInBytes,
      assetData.lengthInBytes,
    );
    await tempFile.writeAsBytes(bytes, flush: true);
    if (await targetFile.exists()) {
      await targetFile.delete();
    }
    return tempFile.rename(targetFile.path);
  }

  String _configureExecutionProvider(
    OrtSessionOptions options,
    int intraThreads,
  ) {
    final available = OrtEnv.instance.availableProviders();

    if (Platform.isIOS || Platform.isMacOS) {
      if (available.contains(OrtProvider.coreml)) {
        try {
          if (options.appendCoreMLProvider(CoreMLFlags.useNone)) {
            return 'CoreML + CPU';
          }
        } catch (_) {
          // Fall through to CPU.
        }
      }
    }

    // Use standard ORT CPU provider (ARM64 NEON MLAS kernels on Android).
    // Avoids Android XNNPACK threadpool SIGABRT conflicts and vendor NNAPI
    // FP16 precision relaxation on cluttered outdoor scenes.
    try {
      options.appendCPUProvider(CPUFlags.useArena);
    } catch (_) {
      // CPU provider is always registered by default if explicit append fails.
    }
    return 'CPU FP32 ($intraThreads threads)';
  }

  void _verifySignature({
    required OrtSession session,
    required String expectedInput,
    required String expectedOutput,
    required String modelLabel,
  }) {
    if (!session.inputNames.contains(expectedInput)) {
      throw ModnetInferenceException(
        'Unexpected $modelLabel input names: ${session.inputNames}. '
        'Expected "$expectedInput".',
      );
    }
    if (!session.outputNames.contains(expectedOutput)) {
      throw ModnetInferenceException(
        'Unexpected $modelLabel output names: ${session.outputNames}. '
        'Expected "$expectedOutput".',
      );
    }
  }

  /// Runs synchronous MODNet inference inside a worker isolate.
  static Float32List runInferenceSync({
    required int sessionAddress,
    required Float32List nchwInput,
    required int width,
    required int height,
  }) =>
      _runSingleChannelOutputSync(
        sessionAddress: sessionAddress,
        inputName: ModnetModelSpec.inputName,
        outputName: ModnetModelSpec.outputName,
        nchwInput: nchwInput,
        width: width,
        height: height,
        minMaxNormalize: false,
      );

  /// Runs synchronous PP-HumanSeg (`192 x 192`) human silhouette segmentation
  /// inside a worker isolate and extracts channel `1` (already softmaxed
  /// human probability `[0.0, 1.0]`).
  static Float32List runPPHumanSegSync({
    required int sessionAddress,
    required Float32List nchwInput,
  }) =>
      _runSingleChannelOutputSync(
        sessionAddress: sessionAddress,
        inputName: PPHumanSegModelSpec.inputName,
        outputName: PPHumanSegModelSpec.outputName,
        nchwInput: nchwInput,
        width: PPHumanSegModelSpec.inputSize,
        height: PPHumanSegModelSpec.inputSize,
        channelIndex: PPHumanSegModelSpec.humanClassIndex,
        minMaxNormalize: false,
      );

  /// Runs synchronous U2NetP semantic saliency inference (`320 x 320`) inside
  /// a worker isolate and min-max normalizes the output mask to `[0.0, 1.0]`.
  static Float32List runU2NetPSync({
    required int sessionAddress,
    required Float32List nchwInput,
  }) =>
      _runSingleChannelOutputSync(
        sessionAddress: sessionAddress,
        inputName: U2NetPModelSpec.inputName,
        outputName: U2NetPModelSpec.outputName,
        nchwInput: nchwInput,
        width: U2NetPModelSpec.inputSize,
        height: U2NetPModelSpec.inputSize,
        minMaxNormalize: true,
      );

  static Float32List _runSingleChannelOutputSync({
    required int sessionAddress,
    required String inputName,
    required String outputName,
    required Float32List nchwInput,
    required int width,
    required int height,
    int channelIndex = 0,
    required bool minMaxNormalize,
  }) {
    final session = OrtSession.fromAddress(sessionAddress);
    OrtValueTensor? inputTensor;
    OrtRunOptions? runOptions;
    List<OrtValue?>? outputs;

    try {
      inputTensor = OrtValueTensor.createTensorWithDataList(
        nchwInput,
        [1, 3, height, width],
      );
      runOptions = OrtRunOptions();
      outputs = session.run(
        runOptions,
        {inputName: inputTensor},
        [outputName],
      );

      if (outputs.isEmpty || outputs.first == null) {
        throw const ModnetInferenceException(
          'ONNX model returned an empty output tensor.',
        );
      }

      final outputTensor = outputs.first! as OrtValueTensor;
      final nested = outputTensor.value as List;
      final rows = nested[0][channelIndex] as List;
      final outHeight = rows.length;
      final outWidth = (rows[0] as List).length;
      final alpha = Float32List(outWidth * outHeight);

      var idx = 0;
      var minVal = double.infinity;
      var maxVal = double.negativeInfinity;
      for (var y = 0; y < outHeight; y++) {
        final row = rows[y] as List;
        for (var x = 0; x < outWidth; x++) {
          final v = (row[x] as num).toDouble();
          if (minMaxNormalize) {
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
            alpha[idx++] = v;
          } else {
            alpha[idx++] = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
          }
        }
      }

      if (minMaxNormalize) {
        final span = maxVal - minVal;
        if (span > 1e-6) {
          final invSpan = 1.0 / span;
          for (var i = 0; i < alpha.length; i++) {
            alpha[i] = ((alpha[i] - minVal) * invSpan).clamp(0.0, 1.0);
          }
        } else {
          alpha.fillRange(0, alpha.length, 0.0);
        }
      }
      return alpha;
    } finally {
      inputTensor?.release();
      runOptions?.release();
      if (outputs != null) {
        for (final value in outputs) {
          value?.release();
        }
      }
    }
  }

  /// Releases the cached ONNX Runtime sessions and environment.
  Future<void> dispose() async {
    final modnet = _modnetSession;
    final ppHumanSeg = _ppHumanSegSession;
    final u2netp = _u2netpSession;
    _modnetSession = null;
    _ppHumanSegSession = null;
    _u2netpSession = null;
    _initCompleter = null;
    if (modnet != null) {
      await modnet.release();
    }
    if (ppHumanSeg != null) {
      await ppHumanSeg.release();
    }
    if (u2netp != null) {
      await u2netp.release();
    }
    _modnetOptions?.release();
    _modnetOptions = null;
    _ppHumanSegOptions?.release();
    _ppHumanSegOptions = null;
    _u2netpOptions?.release();
    _u2netpOptions = null;
    if (_envInitialized) {
      OrtEnv.instance.release();
      _envInitialized = false;
    }
  }
}
