import "package:flutter/material.dart";
import "api.dart";

class CaregiverScreen extends StatefulWidget {
  const CaregiverScreen({super.key, required this.apiBaseUrl, required this.sessionId});

  final String apiBaseUrl;
  final String sessionId;

  @override
  State<CaregiverScreen> createState() => _CaregiverScreenState();
}

const _rank = {"urgent": 0, "important": 1, "review": 2, "info": 3};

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
      alerts.sort((a, b) => (_rank[a.priority] ?? 9).compareTo(_rank[b.priority] ?? 9));
      setState(() => _alerts = alerts);
    } catch (_) {
      // keep the current list on a transient error
    } finally {
      setState(() => _loading = false);
    }
  }

  Future<void> _acknowledge(Alert a) async {
    await _api.acknowledge(a.id);
    await _refresh();
  }

  bool _actNow(Alert a) => a.priority == "urgent" || a.priority == "important";

  Color _priorityColor(String priority) {
    switch (priority) {
      case "urgent":
        return Colors.red.shade700;
      case "important":
        return Colors.orange.shade700;
      case "review":
        return Colors.blueGrey.shade400;
      default:
        return Colors.blueGrey.shade300;
    }
  }

  Widget _sectionHeader(String title, int count) => Padding(
        padding: const EdgeInsets.fromLTRB(4, 16, 4, 8),
        child: Text("$title ($count)",
            style: const TextStyle(fontSize: 13, fontWeight: FontWeight.bold, letterSpacing: 0.5)),
      );

  Widget _card(Alert a) => Card(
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

  @override
  Widget build(BuildContext context) {
    final actNow = _alerts.where(_actNow).toList();
    final review = _alerts.where((a) => !_actNow(a)).toList();

    return Scaffold(
      appBar: AppBar(
        title: const Text("Caregiver alerts"),
        actions: [IconButton(onPressed: _refresh, icon: const Icon(Icons.refresh))],
      ),
      body: RefreshIndicator(
        onRefresh: _refresh,
        child: _alerts.isEmpty
            ? ListView(children: [
                const SizedBox(height: 120),
                Center(
                  child: Text(_loading ? "Loading..." : "No pending alerts",
                      style: const TextStyle(fontSize: 18, color: Colors.grey)),
                ),
              ])
            : ListView(
                padding: const EdgeInsets.all(12),
                children: [
                  if (actNow.isNotEmpty) _sectionHeader("NEEDS ATTENTION NOW", actNow.length),
                  ...actNow.map(_card),
                  if (review.isNotEmpty) _sectionHeader("FOR REVIEW", review.length),
                  ...review.map(_card),
                ],
              ),
      ),
    );
  }
}
