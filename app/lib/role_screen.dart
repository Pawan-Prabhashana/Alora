import "package:flutter/material.dart";
import "api.dart";
import "caregiver_screen.dart";
import "patient_screen.dart";
import "safeguarding_screen.dart";

class RoleScreen extends StatelessWidget {
  const RoleScreen({super.key, required this.apiBaseUrl, required this.sessionId});

  final String apiBaseUrl;
  final String sessionId;

  void _open(BuildContext context, Widget screen) =>
      Navigator.of(context).push(MaterialPageRoute(builder: (_) => screen));

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: Center(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(24),
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 420),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text("Alora",
                      textAlign: TextAlign.center, style: Theme.of(context).textTheme.displaySmall),
                  const SizedBox(height: 8),
                  const Text("Who is using this phone?",
                      textAlign: TextAlign.center, style: TextStyle(fontSize: 20)),
                  const SizedBox(height: 32),
                  _RoleButton(
                    icon: Icons.chat_bubble_outline,
                    label: "I want to talk to Alora",
                    onTap: () => _open(context, PatientScreen(apiBaseUrl: apiBaseUrl, sessionId: sessionId)),
                  ),
                  _RoleButton(
                    icon: Icons.favorite_border,
                    label: "I am a caregiver",
                    onTap: () => _open(context, CaregiverScreen(apiBaseUrl: apiBaseUrl, sessionId: sessionId)),
                  ),
                  _RoleButton(
                    icon: Icons.shield_outlined,
                    label: "I am the safeguarding contact",
                    onTap: () => _open(
                        context, SafeguardingScreen(api: AloraApi(apiBaseUrl), sessionId: sessionId)),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _RoleButton extends StatelessWidget {
  const _RoleButton({required this.icon, required this.label, required this.onTap});

  final IconData icon;
  final String label;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.only(bottom: 16),
        child: FilledButton.tonalIcon(
          onPressed: onTap,
          icon: Icon(icon, size: 28),
          label: Text(label, style: const TextStyle(fontSize: 19)),
          style: FilledButton.styleFrom(
            minimumSize: const Size.fromHeight(76),
            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
          ),
        ),
      );
}
