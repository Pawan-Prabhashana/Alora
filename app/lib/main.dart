import "package:flutter/material.dart";
import "role_screen.dart";

// Override for a phone or emulator, for example:
//   flutter run --dart-define=ALORA_API=http://192.168.1.20:8000
// The Android emulator reaches the host machine at http://10.0.2.2:8000.
const String kApiBaseUrl = String.fromEnvironment("ALORA_API", defaultValue: "http://localhost:8000");
const String kSessionId = "demo-session";

void main() => runApp(const AloraApp());

class AloraApp extends StatelessWidget {
  const AloraApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: "Alora",
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF3B6FB6)),
        useMaterial3: true,
      ),
      home: const RoleScreen(apiBaseUrl: kApiBaseUrl, sessionId: kSessionId),
    );
  }
}
