import "package:flutter/material.dart";
import "patient_screen.dart";
import "caregiver_screen.dart";

// For the Android emulator reaching a server on the host machine, use 10.0.2.2.
// For iOS simulator or desktop/web, use localhost.
const String kApiBaseUrl = "http://localhost:8000";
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
      home: const HomeShell(),
    );
  }
}

class HomeShell extends StatefulWidget {
  const HomeShell({super.key});

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  int _index = 0;

  @override
  Widget build(BuildContext context) {
    final pages = [
      const PatientScreen(apiBaseUrl: kApiBaseUrl, sessionId: kSessionId),
      const CaregiverScreen(apiBaseUrl: kApiBaseUrl, sessionId: kSessionId),
    ];
    return Scaffold(
      body: pages[_index],
      bottomNavigationBar: NavigationBar(
        selectedIndex: _index,
        onDestinationSelected: (i) => setState(() => _index = i),
        destinations: const [
          NavigationDestination(icon: Icon(Icons.chat_bubble_outline), label: "Companion"),
          NavigationDestination(icon: Icon(Icons.favorite_border), label: "Caregiver"),
        ],
      ),
    );
  }
}
