import "package:flutter/material.dart";
import "api.dart";

class CaregiverScreen extends StatefulWidget {
  const CaregiverScreen({super.key, required this.apiBaseUrl, required this.sessionId});

  final String apiBaseUrl;
  final String sessionId;

  @override
  State<CaregiverScreen> createState() => _CaregiverScreenState();
}

class _CaregiverScreenState extends State<CaregiverScreen> {
  late final AloraApi _api = AloraApi(widget.apiBaseUrl);
  List<Alert> _alerts = [];
  bool _loading = false;

  @override
  void initState() {
    super.initState();
    _refresh();
  }

  Future<void> _refresh() async {
    setState(() => _loading = true);
    try {
      final alerts = await _api.alerts(widget.sessionId);
      setState(() => _alerts = alerts);
    } catch (_) {
      // leave the current list in place on a transient error
    } finally {
      setState(() => _loading = false);
    }
  }

  Future<void> _acknowledge(Alert a) async {
    await _api.acknowledge(a.id);
    await _refresh();
  }

  Color _priorityColor(String priority) {
    switch (priority) {
      case "urgent":
        return Colors.red.shade700;
      case "important":
        return Colors.orange.shade700;
      default:
        return Colors.blueGrey;
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text("Caregiver alerts"),
        actions: [IconButton(onPressed: _refresh, icon: const Icon(Icons.refresh))],
      ),
      body: RefreshIndicator(
        onRefresh: _refresh,
        child: _alerts.isEmpty
            ? ListView(
                children: [
                  const SizedBox(height: 120),
                  Center(
                    child: Text(
                      _loading ? "Loading..." : "No pending alerts",
                      style: const TextStyle(fontSize: 18, color: Colors.grey),
                    ),
                  ),
                ],
              )
            : ListView.separated(
                padding: const EdgeInsets.all(12),
                itemCount: _alerts.length,
                separatorBuilder: (_, __) => const SizedBox(height: 8),
                itemBuilder: (context, i) {
                  final a = _alerts[i];
                  return Card(
                    child: ListTile(
                      leading: CircleAvatar(
                        backgroundColor: _priorityColor(a.priority),
                        child: Text(a.categories.isNotEmpty ? a.categories.first : "!",
                            style: const TextStyle(color: Colors.white, fontSize: 12)),
                      ),
                      title: Text(a.priority.toUpperCase(),
                          style: TextStyle(color: _priorityColor(a.priority), fontWeight: FontWeight.bold)),
                      subtitle: Text(a.patientText),
                      trailing: TextButton(onPressed: () => _acknowledge(a), child: const Text("Acknowledge")),
                      isThreeLine: true,
                    ),
                  );
                },
              ),
      ),
    );
  }
}
