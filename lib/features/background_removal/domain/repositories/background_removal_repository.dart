import '../../data/models/alpha_refinement_config.dart';
import '../entities/background_removal_result.dart';

/// Contract for offline portrait background removal.
abstract interface class BackgroundRemovalRepository {
  /// Loads and caches the MODNet ONNX inference session once.
  Future<void> initializeModel();

  /// Runs end-to-end offline background removal while preserving original dimensions.
  Future<BackgroundRemovalResult> removeBackground(
    String imagePath, {
    AlphaRefinementConfig refinementConfig = const AlphaRefinementConfig(),
    void Function(ProcessingStage stage, double progress)? onProgress,
  });

  /// Saves the full-resolution transparent PNG at [pngFilePath] to the device gallery.
  Future<void> saveResultToGallery(String pngFilePath);

  /// Composites the full-resolution transparent PNG onto [argbColor] and returns the new PNG path.
  Future<String> exportWithSolidBackground({
    required String transparentPngPath,
    required int argbColor,
  });

  /// Releases native ONNX Runtime session resources.
  Future<void> dispose();
}
