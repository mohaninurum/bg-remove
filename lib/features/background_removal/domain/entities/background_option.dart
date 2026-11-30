import 'package:flutter/material.dart';

/// Represents a preview background choice rendered behind the transparent cutout.
class BackgroundOption {
  const BackgroundOption({
    required this.id,
    required this.label,
    this.color,
  });

  final String id;
  final String label;

  /// Null indicates a transparent checkerboard background.
  final Color? color;

  bool get isTransparent => color == null;

  static const BackgroundOption transparent = BackgroundOption(
    id: 'transparent',
    label: 'Transparent',
  );

  static const List<BackgroundOption> presets = [
    transparent,
    BackgroundOption(id: 'white', label: 'White', color: Colors.white),
    BackgroundOption(
      id: 'studio_gray',
      label: 'Studio Gray',
      color: Color(0xFFE5E7EB),
    ),
    BackgroundOption(id: 'black', label: 'Black', color: Color(0xFF111827)),
    BackgroundOption(
      id: 'sky_blue',
      label: 'Sky',
      color: Color(0xFFDBEAFE),
    ),
    BackgroundOption(
      id: 'indigo',
      label: 'Indigo',
      color: Color(0xFF3730A3),
    ),
    BackgroundOption(
      id: 'emerald',
      label: 'Mint',
      color: Color(0xFFD1FAE5),
    ),
    BackgroundOption(
      id: 'warm_sand',
      label: 'Sand',
      color: Color(0xFFFEF3C7),
    ),
    BackgroundOption(
      id: 'coral',
      label: 'Coral',
      color: Color(0xFFFEE2E2),
    ),
  ];
}
