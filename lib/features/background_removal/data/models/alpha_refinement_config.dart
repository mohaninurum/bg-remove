/// Configuration for Ultra AI edge-aware hair matting and halo removal.
class AlphaRefinementConfig {
  const AlphaRefinementConfig({
    this.maxWorkingDimension = 1024,
    this.guidedFilterRadius = 2,
    this.guidedFilterEpsilon = 0.00015,
    this.guidedFilterEdgeWeight = 0.75,
    this.colorLineSmallRadius = 4,
    this.colorLineLargeRadius = 12,
    this.colorLineStrength = 0.78,
    this.alphaFloorCut = 0.025,
    this.alphaSpan = 0.93,
    this.foregroundWeightThreshold = 0.85,
    this.backgroundWeightThreshold = 0.06,
    this.dehaloStrength = 1.0,
    this.maxPreviewDimension = 1600,
    this.enableFlipTta = true,
    this.enableLowLightBoost = true,
  });

  /// Longest edge used to compute working-resolution refinement maps
  /// before compositing directly onto full original resolution.
  final int maxWorkingDimension;

  /// Spatial radius (in working-resolution pixels) for the 3-channel RGB Guided Filter.
  final int guidedFilterRadius;

  /// Regularization parameter `eps` controlling 3D RGB edge sensitivity
  /// while preventing singular matrix spikes on isolated 1-2px noise.
  final double guidedFilterEpsilon;

  /// Blend weight of the RGB guided filter inside the edge transition band.
  final double guidedFilterEdgeWeight;

  /// Tight radius for immediate local background/foreground sampling.
  final int colorLineSmallRadius;

  /// Wider fallback radius when tight radius lacks pure F/B samples.
  final int colorLineLargeRadius;

  /// Maximum blend weight `[0..1]` for color-line hair strand separation.
  final double colorLineStrength;

  /// Suppresses faint residual fog below this threshold cleanly to 0.
  final double alphaFloorCut;

  /// Normalization span mapping `[alphaFloorCut .. alphaFloorCut + alphaSpan]` to `[0..1]`.
  final double alphaSpan;

  /// Minimum alpha confidence for pixels contributing to local foreground color.
  final double foregroundWeightThreshold;

  /// Maximum alpha for pixels contributing to local background color estimation.
  final double backgroundWeightThreshold;

  /// Strength `[0..1]` of background color unmixing along semi-transparent edges.
  final double dehaloStrength;

  /// Longest edge for lightweight UI before/after preview images.
  final int maxPreviewDimension;

  /// Runs Horizontal-Flip Test-Time Augmentation ensemble with disagreement
  /// suppression to eliminate asymmetric clutter & sharpen hair boundaries.
  final bool enableFlipTta;

  /// Automatically lifts shadows on the resized AI inference tensors when
  /// the photo is low-light/dark, leaving full-res output colors untouched.
  final bool enableLowLightBoost;
}
