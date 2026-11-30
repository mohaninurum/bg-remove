import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../../domain/entities/background_option.dart';
import 'background_preview.dart';

/// Interactive Before/After split slider comparing the original portrait
/// against the transparent/recolored MODNet cutout.
///
/// Pinch-to-zoom and panning run cleanly inside [InteractiveViewer] with zero
/// gesture competition; the divider handle sits outside the viewer and only
/// responds to single-pointer drags.
class BeforeAfterSlider extends StatefulWidget {
  const BeforeAfterSlider({
    super.key,
    required this.originalBytes,
    required this.cutoutBytes,
    required this.backgroundOption,
  });

  final Uint8List originalBytes;
  final Uint8List cutoutBytes;
  final BackgroundOption backgroundOption;

  @override
  State<BeforeAfterSlider> createState() => _BeforeAfterSliderState();
}

class _BeforeAfterSliderState extends State<BeforeAfterSlider> {
  final TransformationController _transformController =
      TransformationController();
  final Set<int> _activePointers = <int>{};
  double _splitFraction = 0.5;
  double _currentScale = 1.0;
  Offset? _doubleTapLocalPos;

  @override
  void initState() {
    super.initState();
    _transformController.addListener(_onTransformChanged);
  }

  @override
  void dispose() {
    _transformController.removeListener(_onTransformChanged);
    _transformController.dispose();
    super.dispose();
  }

  void _onTransformChanged() {
    final scale = _transformController.value.getMaxScaleOnAxis();
    if (mounted) {
      setState(() {
        _currentScale = scale;
      });
    }
  }

  void _resetZoom() {
    _transformController.value = Matrix4.identity();
  }

  void _handleDoubleTap() {
    if (_activePointers.length > 1) return;
    if (_currentScale > 1.05) {
      _resetZoom();
      return;
    }
    const targetScale = 2.5;
    final pos = _doubleTapLocalPos ?? Offset.zero;
    final tx = -pos.dx * (targetScale - 1.0);
    final ty = -pos.dy * (targetScale - 1.0);
    _transformController.value = Matrix4.identity()
      ..translateByDouble(tx, ty, 0.0, 1.0)
      ..scaleByDouble(targetScale, targetScale, 1.0, 1.0);
  }

  void _updateSplitFromHandleDrag(Offset localDelta, double width) {
    // Ignore handle drag if a second finger is active (multi-touch pinch).
    if (_activePointers.length > 1 || width <= 0) return;
    final effectiveWidth = width * _currentScale;
    setState(() {
      _splitFraction =
          (_splitFraction + localDelta.dx / effectiveWidth).clamp(0.02, 0.98);
    });
  }

  @override
  Widget build(BuildContext context) {
    final isZoomed = _currentScale > 1.05;

    return LayoutBuilder(
      builder: (context, constraints) {
        final width = constraints.maxWidth;
        final height = constraints.maxHeight;
        final dividerContentX = width * _splitFraction;

        // Project the divider line's midpoint into viewport coordinates so the
        // handle tracks the zoomed split accurately while staying outside
        // InteractiveViewer's gesture arena.
        final transformedHandle = MatrixUtils.transformPoint(
          _transformController.value,
          Offset(dividerContentX, height / 2),
        );
        final handleX = transformedHandle.dx.clamp(24.0, width - 24.0);
        final handleY = transformedHandle.dy.clamp(48.0, height - 48.0);

        return Listener(
          onPointerDown: (e) {
            setState(() {
              _activePointers.add(e.pointer);
            });
          },
          onPointerUp: (e) {
            setState(() {
              _activePointers.remove(e.pointer);
            });
          },
          onPointerCancel: (e) {
            setState(() {
              _activePointers.remove(e.pointer);
            });
          },
          child: Stack(
            fit: StackFit.expand,
            children: [
              GestureDetector(
                onDoubleTapDown: (details) =>
                    _doubleTapLocalPos = details.localPosition,
                onDoubleTap: _handleDoubleTap,
                child: InteractiveViewer(
                  transformationController: _transformController,
                  minScale: 1.0,
                  maxScale: 6.0,
                  panEnabled: true,
                  scaleEnabled: true,
                  boundaryMargin: const EdgeInsets.all(48),
                  child: SizedBox(
                    width: width,
                    height: height,
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        BackgroundLayer(option: widget.backgroundOption),
                        Image.memory(
                          widget.cutoutBytes,
                          fit: BoxFit.contain,
                          gaplessPlayback: true,
                          filterQuality: FilterQuality.high,
                        ),
                        ClipRect(
                          clipper: _LeftSplitClipper(fraction: _splitFraction),
                          child: Image.memory(
                            widget.originalBytes,
                            fit: BoxFit.contain,
                            gaplessPlayback: true,
                            filterQuality: FilterQuality.high,
                          ),
                        ),
                        Positioned(
                          left: dividerContentX - (1.2 / _currentScale),
                          top: 0,
                          bottom: 0,
                          child: IgnorePointer(
                            child: Container(
                              width: 2.4 / _currentScale,
                              decoration: BoxDecoration(
                                color: Colors.white,
                                boxShadow: [
                                  BoxShadow(
                                    color: Colors.black.withValues(alpha: 0.35),
                                    blurRadius: 4,
                                  ),
                                ],
                              ),
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),

              // Dedicated single-pointer handle outside InteractiveViewer:
              // pinch-zooming or panning the image never moves the slider.
              if (_activePointers.length <= 1)
                Positioned(
                  left: handleX - 26,
                  top: handleY - 26,
                  width: 52,
                  height: 52,
                  child: GestureDetector(
                    behavior: HitTestBehavior.opaque,
                    onHorizontalDragUpdate: (d) =>
                        _updateSplitFromHandleDrag(d.delta, width),
                    child: Center(
                      child: Container(
                        width: 42,
                        height: 42,
                        decoration: BoxDecoration(
                          color: Colors.white,
                          shape: BoxShape.circle,
                          boxShadow: [
                            BoxShadow(
                              color: Colors.black.withValues(alpha: 0.32),
                              blurRadius: 8,
                              offset: const Offset(0, 2),
                            ),
                          ],
                        ),
                        child: const Icon(
                          Icons.compare_arrows_rounded,
                          color: Colors.black87,
                          size: 22,
                        ),
                      ),
                    ),
                  ),
                ),

              // Fixed corner tags & zoom reset chip.
              const Positioned(
                top: 12,
                left: 12,
                child: IgnorePointer(child: _ComparisonTag(label: 'BEFORE')),
              ),
              const Positioned(
                top: 12,
                right: 12,
                child: IgnorePointer(child: _ComparisonTag(label: 'AFTER')),
              ),
              if (isZoomed)
                Positioned(
                  bottom: 12,
                  right: 12,
                  child: ActionChip(
                    avatar: const Icon(Icons.zoom_out_map_rounded, size: 16),
                    label: Text('${_currentScale.toStringAsFixed(1)}× • Reset'),
                    onPressed: _resetZoom,
                  ),
                ),
            ],
          ),
        );
      },
    );
  }
}

class _LeftSplitClipper extends CustomClipper<Rect> {
  const _LeftSplitClipper({required this.fraction});

  final double fraction;

  @override
  Rect getClip(Size size) {
    return Rect.fromLTRB(0, 0, size.width * fraction, size.height);
  }

  @override
  bool shouldReclip(covariant _LeftSplitClipper oldClipper) {
    return oldClipper.fraction != fraction;
  }
}

class _ComparisonTag extends StatelessWidget {
  const _ComparisonTag({required this.label});

  final String label;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
      decoration: BoxDecoration(
        color: Colors.black.withValues(alpha: 0.55),
        borderRadius: BorderRadius.circular(20),
      ),
      child: Text(
        label,
        style: const TextStyle(
          color: Colors.white,
          fontSize: 11,
          fontWeight: FontWeight.w700,
          letterSpacing: 0.8,
        ),
      ),
    );
  }
}
