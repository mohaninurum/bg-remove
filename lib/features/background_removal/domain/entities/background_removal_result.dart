import 'dart:typed_data';

import 'matting_metrics.dart';

/// Granular pipeline stages surfaced to the UI progress indicator.
enum ProcessingStage {
  idle('Ready', 0.0),
  initializingModel('Loading MODNet AI model...', 0.1),
  decodingImage('Reading full-resolution photo...', 0.2),
  runningInference('Ultra AI segmentation, TTA & hair matting...', 0.45),
  refiningEdges('Refining edges & removing halos...', 0.68),
  compositingFullRes('Applying alpha to original resolution...', 0.84),
  encodingPng('Encoding lossless transparent PNG...', 0.94),
  completed('Background removed', 1.0),
  error('Processing failed', 0.0);

  const ProcessingStage(this.label, this.defaultProgress);

  final String label;
  final double defaultProgress;
}

/// Complete output of an offline background removal operation.
class BackgroundRemovalResult {
  const BackgroundRemovalResult({
    required this.sourcePath,
    required this.outputPngPath,
    required this.originalPreviewBytes,
    required this.cutoutPreviewBytes,
    required this.metrics,
  });

  final String sourcePath;

  /// Path to the full-resolution lossless transparent PNG written to disk.
  final String outputPngPath;

  /// Screen-sized preview of the orientation-corrected original image.
  final Uint8List originalPreviewBytes;

  /// Screen-sized preview of the transparent cutout (same dimensions as originalPreviewBytes).
  final Uint8List cutoutPreviewBytes;

  final MattingMetrics metrics;
}
