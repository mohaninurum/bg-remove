import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:onnxruntime_v2/onnxruntime_v2.dart';
import 'package:path_provider/path_provider.dart';

import '../models/modnet_model_spec.dart';

/// Exception thrown when ONNX Runtime initialization or inference fails.
class ModnetInferenceException implements Exception {
  const ModnetInferenceException(this.message, [this.cause]);

  final String message;
  final Object? cause;

  @override
  String toString() => 'ModnetInferenceException: $message';
}

/// Manages the lifecycle of the single cached MODNet ONNX Runtime session.
///
/// The model is copied from Flutter assets to app-private storage once and
/// loaded via `OrtSession.fromFile` so native C++ memory does not hold an extra
/// Dart copy of the ~25 MB weights buffer.
class ModnetService {
  OrtSession? _session;
  OrtSessionOptions? _sessionOptions;
  Completer<void>? _initCompleter;
  String _executionProvider = 'CPU';
  bool _envInitialized = false;

  bool get isInitialized => _session != null;
  String get executionProvider => _executionProvider;

  int get sessionAddress {
    final session = _session;
    if (session == null) {
      throw const ModnetInferenceException(
        'MODNet session is not initialized.',
      );
    }
    return session.address;
  }

  /// Initializes ONNX Runtime and loads the MODNet model once.
  /// Concurrent calls await the same initialization future.
  Future<void> initialize() async {
    if (_session != null) return;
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

      final modelFile = await _ensureModelFileOnDisk();

      final options = OrtSessionOptions();
      final cpuCores = Platform.numberOfProcessors;
      // 2-4 intra-op threads keeps big.LITTLE mobile CPUs fast without
      // thermal throttling or thread contention.
      final intraThreads = cpuCores.clamp(2, 4);
      options.setIntraOpNumThreads(intraThreads);
      options.setInterOpNumThreads(1);
      options.setSessionExecutionMode(OrtSessionExecutionMode.ortSequential);
      options.setSessionGraphOptimizationLevel(
        GraphOptimizationLevel.ortEnableAll,
      );

      _executionProvider = _configureExecutionProvider(options);

      final session = OrtSession.fromFile(modelFile, options);
      _verifyModelSignature(session);

      _sessionOptions = options;
      _session = session;
      completer.complete();
    } catch (e, st) {
      _initCompleter = null;
      completer.completeError(
        ModnetInferenceException('Failed to initialize MODNet: $e', e),
        st,
      );
      rethrow;
    }
  }

  Future<File> _ensureModelFileOnDisk() async {
    final supportDir = await getApplicationSupportDirectory();
    final modelsDir = Directory('${supportDir.path}/models');
    if (!await modelsDir.exists()) {
      await modelsDir.create(recursive: true);
    }

    final targetFile = File('${modelsDir.path}/${ModnetModelSpec.localFileName}');
    final assetData = await rootBundle.load(ModnetModelSpec.assetPath);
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

  String _configureExecutionProvider(OrtSessionOptions options) {
    final available = OrtEnv.instance.availableProviders();

    if (Platform.isIOS || Platform.isMacOS) {
      if (available.contains(OrtProvider.coreml)) {
        try {
          if (options.appendCoreMLProvider(CoreMLFlags.useNone)) {
            return 'CoreML + CPU';
          }
        } catch (_) {
          // Fall through to XNNPACK / CPU.
        }
      }
    }

    if (Platform.isAndroid) {
      // Prefer XNNPACK (exact IEEE-754 FP32 ARM NEON) over NNAPI on Android:
      // vendor NNAPI drivers frequently relax FP16 precision or split MODNet
      // Resize/InstanceNormalization subgraphs, causing both slower inference
      // and false-positive background retention on cluttered outdoor scenes.
      if (available.contains(OrtProvider.xnnpack)) {
        try {
          if (options.appendXnnpackProvider()) {
            return 'XNNPACK (FP32)';
          }
        } catch (_) {
          // Fall through to CPU.
        }
      }
    }

    if (available.contains(OrtProvider.xnnpack)) {
      try {
        if (options.appendXnnpackProvider()) {
          return 'XNNPACK';
        }
      } catch (_) {
        // Fall through to default CPU.
      }
    }

    try {
      options.appendCPUProvider(CPUFlags.useArena);
    } catch (_) {
      // CPU provider is always registered by default if explicit append fails.
    }
    return 'CPU (${Platform.numberOfProcessors.clamp(2, 4)} threads)';
  }

  void _verifyModelSignature(OrtSession session) {
    if (!session.inputNames.contains(ModnetModelSpec.inputName)) {
      throw ModnetInferenceException(
        'Unexpected MODNet input names: ${session.inputNames}. '
        'Expected "${ModnetModelSpec.inputName}".',
      );
    }
    if (!session.outputNames.contains(ModnetModelSpec.outputName)) {
      throw ModnetInferenceException(
        'Unexpected MODNet output names: ${session.outputNames}. '
        'Expected "${ModnetModelSpec.outputName}".',
      );
    }
  }

  /// Runs synchronous MODNet inference inside a worker isolate using the shared
  /// native `OrtSession` pointer address.
  ///
  /// [nchwInput] must be a `Float32List` of length `3 * width * height` in
  /// NCHW RGB order normalized to `[-1.0, 1.0]`.
  /// Returns a flat `Float32List` alpha matte of length `width * height` in `[0.0, 1.0]`.
  static Float32List runInferenceSync({
    required int sessionAddress,
    required Float32List nchwInput,
    required int width,
    required int height,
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
        {ModnetModelSpec.inputName: inputTensor},
        [ModnetModelSpec.outputName],
      );

      if (outputs.isEmpty || outputs.first == null) {
        throw const ModnetInferenceException(
          'MODNet returned an empty output tensor.',
        );
      }

      final outputTensor = outputs.first! as OrtValueTensor;
      final nested = outputTensor.value as List;
      // Output shape is [1, 1, height, width].
      final rows = nested[0][0] as List;
      final outHeight = rows.length;
      final outWidth = (rows[0] as List).length;
      final alpha = Float32List(outWidth * outHeight);

      var idx = 0;
      for (var y = 0; y < outHeight; y++) {
        final row = rows[y] as List;
        for (var x = 0; x < outWidth; x++) {
          final v = (row[x] as num).toDouble();
          alpha[idx++] = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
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

  /// Releases the cached ONNX Runtime session and environment.
  Future<void> dispose() async {
    final session = _session;
    _session = null;
    _initCompleter = null;
    if (session != null) {
      await session.release();
    }
    _sessionOptions?.release();
    _sessionOptions = null;
    if (_envInitialized) {
      OrtEnv.instance.release();
      _envInitialized = false;
    }
  }
}
