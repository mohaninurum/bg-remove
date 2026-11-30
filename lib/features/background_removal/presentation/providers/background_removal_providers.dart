import 'dart:io';
import 'dart:ui' show Rect;

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:image_picker/image_picker.dart';
import 'package:share_plus/share_plus.dart';

import '../../data/models/alpha_refinement_config.dart';
import '../../data/repositories/background_removal_repository_impl.dart';
import '../../data/services/modnet_service.dart';
import '../../domain/entities/background_option.dart';
import '../../domain/entities/background_removal_result.dart';
import '../../domain/repositories/background_removal_repository.dart';

final modnetServiceProvider = Provider<ModnetService>((ref) {
  final service = ModnetService();
  ref.onDispose(() {
    service.dispose();
  });
  return service;
});

final backgroundRemovalRepositoryProvider =
    Provider<BackgroundRemovalRepository>((ref) {
  return BackgroundRemovalRepositoryImpl(
    modnetService: ref.watch(modnetServiceProvider),
  );
});

final imagePickerProvider = Provider<ImagePicker>((ref) => ImagePicker());

class BackgroundRemovalState {
  const BackgroundRemovalState({
    this.isModelReady = false,
    this.isModelLoading = false,
    this.selectedImagePath,
    this.isProcessing = false,
    this.isSaving = false,
    this.isSharing = false,
    this.stage = ProcessingStage.idle,
    this.progress = 0.0,
    this.result,
    this.selectedBackground = BackgroundOption.transparent,
    this.showComparisonSlider = true,
    this.errorMessage,
    this.statusMessage,
  });

  final bool isModelReady;
  final bool isModelLoading;
  final String? selectedImagePath;
  final bool isProcessing;
  final bool isSaving;
  final bool isSharing;
  final ProcessingStage stage;
  final double progress;
  final BackgroundRemovalResult? result;
  final BackgroundOption selectedBackground;
  final bool showComparisonSlider;
  final String? errorMessage;
  final String? statusMessage;

  bool get hasSelection => selectedImagePath != null;
  bool get hasResult => result != null;
  bool get isBusy => isProcessing || isSaving || isSharing;

  BackgroundRemovalState copyWith({
    bool? isModelReady,
    bool? isModelLoading,
    String? selectedImagePath,
    bool clearSelectedImage = false,
    bool? isProcessing,
    bool? isSaving,
    bool? isSharing,
    ProcessingStage? stage,
    double? progress,
    BackgroundRemovalResult? result,
    bool clearResult = false,
    BackgroundOption? selectedBackground,
    bool? showComparisonSlider,
    String? errorMessage,
    bool clearError = false,
    String? statusMessage,
    bool clearStatus = false,
  }) {
    return BackgroundRemovalState(
      isModelReady: isModelReady ?? this.isModelReady,
      isModelLoading: isModelLoading ?? this.isModelLoading,
      selectedImagePath: clearSelectedImage
          ? null
          : (selectedImagePath ?? this.selectedImagePath),
      isProcessing: isProcessing ?? this.isProcessing,
      isSaving: isSaving ?? this.isSaving,
      isSharing: isSharing ?? this.isSharing,
      stage: stage ?? this.stage,
      progress: progress ?? this.progress,
      result: clearResult ? null : (result ?? this.result),
      selectedBackground: selectedBackground ?? this.selectedBackground,
      showComparisonSlider: showComparisonSlider ?? this.showComparisonSlider,
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      statusMessage: clearStatus ? null : (statusMessage ?? this.statusMessage),
    );
  }
}

class BackgroundRemovalController extends Notifier<BackgroundRemovalState> {
  @override
  BackgroundRemovalState build() {
    // Let the first Flutter frame render smoothly before warming up native ONNX models.
    Future.delayed(const Duration(milliseconds: 350), initializeModel);
    return const BackgroundRemovalState();
  }

  BackgroundRemovalRepository get _repository =>
      ref.read(backgroundRemovalRepositoryProvider);

  Future<void> initializeModel() async {
    if (state.isModelReady || state.isModelLoading) return;
    state = state.copyWith(isModelLoading: true, clearError: true);
    try {
      await _repository.initializeModel();
      state = state.copyWith(
        isModelReady: true,
        isModelLoading: false,
      );
    } catch (e) {
      state = state.copyWith(
        isModelLoading: false,
        errorMessage: 'Failed to load offline AI model: $e',
      );
    }
  }

  /// Picks a full-resolution image without recompression or downscaling.
  Future<void> pickImage(ImageSource source) async {
    if (state.isProcessing) return;
    state = state.copyWith(clearError: true, clearStatus: true);
    try {
      final picker = ref.read(imagePickerProvider);
      final file = await picker.pickImage(
        source: source,
        requestFullMetadata: true,
      );
      if (file == null) return;

      await _deletePreviousOutput();
      state = state.copyWith(
        selectedImagePath: file.path,
        clearResult: true,
        stage: ProcessingStage.idle,
        progress: 0.0,
        selectedBackground: BackgroundOption.transparent,
      );
    } catch (e) {
      state = state.copyWith(
        errorMessage: 'Unable to access photo: $e',
      );
    }
  }

  /// Sets an image path directly (useful for testing or external intents).
  void setImagePath(String path) {
    if (state.isProcessing) return;
    state = state.copyWith(
      selectedImagePath: path,
      clearResult: true,
      clearError: true,
      clearStatus: true,
      stage: ProcessingStage.idle,
      progress: 0.0,
    );
  }

  Future<void> removeBackground() async {
    final imagePath = state.selectedImagePath;
    if (imagePath == null || state.isProcessing) return;

    await _deletePreviousOutput();
    state = state.copyWith(
      isProcessing: true,
      clearResult: true,
      clearError: true,
      clearStatus: true,
      stage: ProcessingStage.initializingModel,
      progress: 0.08,
    );

    try {
      final result = await _repository.removeBackground(
        imagePath,
        refinementConfig: const AlphaRefinementConfig(),
        onProgress: (stage, progress) {
          state = state.copyWith(stage: stage, progress: progress);
        },
      );
      state = state.copyWith(
        isModelReady: true,
        isProcessing: false,
        stage: ProcessingStage.completed,
        progress: 1.0,
        result: result,
        showComparisonSlider: true,
      );
    } catch (e) {
      state = state.copyWith(
        isProcessing: false,
        stage: ProcessingStage.error,
        progress: 0.0,
        errorMessage: e.toString().replaceFirst('ImageProcessingException: ', ''),
      );
    }
  }

  void selectBackground(BackgroundOption option) {
    state = state.copyWith(selectedBackground: option, clearStatus: true);
  }

  void setComparisonMode(bool showSlider) {
    state = state.copyWith(showComparisonSlider: showSlider);
  }

  Future<void> saveTransparentPng({bool applySelectedBackground = false}) async {
    final result = state.result;
    if (result == null || state.isBusy) return;

    state = state.copyWith(isSaving: true, clearError: true, clearStatus: true);
    String? tempCompositePath;
    try {
      var pathToSave = result.outputPngPath;
      if (applySelectedBackground && state.selectedBackground.color != null) {
        tempCompositePath = await _repository.exportWithSolidBackground(
          transparentPngPath: result.outputPngPath,
          argbColor: state.selectedBackground.color!.toARGB32(),
        );
        pathToSave = tempCompositePath;
      }

      await _repository.saveResultToGallery(pathToSave);
      final label = applySelectedBackground && state.selectedBackground.color != null
          ? '${state.selectedBackground.label} background PNG'
          : 'Transparent PNG';
      state = state.copyWith(
        isSaving: false,
        statusMessage:
            'Saved $label (${result.metrics.resolutionLabel}) to Gallery.',
      );
    } catch (e) {
      state = state.copyWith(
        isSaving: false,
        errorMessage: 'Failed to save PNG: $e',
      );
    } finally {
      if (tempCompositePath != null) {
        final f = File(tempCompositePath);
        if (await f.exists()) {
          await f.delete();
        }
      }
    }
  }

  Future<void> shareProcessedImage({
    Rect? shareOrigin,
    bool applySelectedBackground = false,
  }) async {
    final result = state.result;
    if (result == null || state.isBusy) return;

    state = state.copyWith(isSharing: true, clearError: true, clearStatus: true);
    String? tempCompositePath;
    try {
      var pathToShare = result.outputPngPath;
      if (applySelectedBackground && state.selectedBackground.color != null) {
        tempCompositePath = await _repository.exportWithSolidBackground(
          transparentPngPath: result.outputPngPath,
          argbColor: state.selectedBackground.color!.toARGB32(),
        );
        pathToShare = tempCompositePath;
      }

      await SharePlus.instance.share(
        ShareParams(
          files: [XFile(pathToShare, mimeType: 'image/png')],
          text:
              'Portrait cutout (${result.metrics.resolutionLabel}) processed offline',
          sharePositionOrigin: shareOrigin,
        ),
      );
      state = state.copyWith(isSharing: false);
    } catch (e) {
      state = state.copyWith(
        isSharing: false,
        errorMessage: 'Failed to share image: $e',
      );
    } finally {
      if (tempCompositePath != null) {
        final f = File(tempCompositePath);
        if (await f.exists()) {
          await f.delete();
        }
      }
    }
  }

  Future<void> reset() async {
    if (state.isProcessing) return;
    await _deletePreviousOutput();
    state = BackgroundRemovalState(
      isModelReady: state.isModelReady,
      isModelLoading: state.isModelLoading,
    );
  }

  void dismissFeedback() {
    state = state.copyWith(clearError: true, clearStatus: true);
  }

  Future<void> _deletePreviousOutput() async {
    final prev = state.result?.outputPngPath;
    if (prev != null) {
      final f = File(prev);
      if (await f.exists()) {
        await f.delete();
      }
    }
  }
}

final backgroundRemovalControllerProvider =
    NotifierProvider<BackgroundRemovalController, BackgroundRemovalState>(
  BackgroundRemovalController.new,
);
