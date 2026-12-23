import "package:flutter/material.dart";
import "api.dart";

/// For the one person, not the daily caregiver, who is told if the patient says someone is
/// hurting them. The access code is held in memory only, so closing the screen locks it.
class SafeguardingScreen extends StatefulWidget {
  const SafeguardingScreen({super.key, required this.api, required this.sessionId});

  final AloraApi api;
  final String sessionId;

  @override
  State<SafeguardingScreen> createState() => _SafeguardingScreenState();
}

enum _Stage { loading, offline, setup, showCode, locked, open }

class _SafeguardingScreenState extends State<SafeguardingScreen> {
  final _name = TextEditingController();
  final _phone = TextEditingController();
  final _codeField = TextEditingController();
  _Stage _stage = _Stage.loading;
  String _code = "";
  String? _error;
  bool _busy = false;
  List<SafeguardingAlert> _alerts = [];

  @override
  void initState() {
    super.initState();
    _checkStatus();
  }

  @override
  void dispose() {
    _name.dispose();
    _phone.dispose();
    _codeField.dispose();
    super.dispose();
  }

  Future<void> _run(Future<void> Function() action) async {
    if (_busy) return;
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      await action();
    } on AccessDenied {
      _error = _stage == _Stage.setup
          ? "A safeguarding contact is already set."
          : "That code was not recognised. Please check it and try again.";
    } catch (_) {
      _error = "Could not reach Alora. Check the connection and try again.";
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _checkStatus() async {
    setState(() => _stage = _Stage.loading);
    try {
      final configured = await widget.api.safeguardingConfigured(widget.sessionId);
      if (mounted) setState(() => _stage = configured ? _Stage.locked : _Stage.setup);
    } catch (_) {
      if (mounted) setState(() => _stage = _Stage.offline);
    }
  }

  Future<void> _save() async {
    final name = _name.text.trim();
    final phone = _phone.text.trim();
    if (name.isEmpty || phone.length < 3) {
      setState(() => _error = "Enter a name and a phone number.");
      return;
    }
    await _run(() async {
      _code = await widget.api.setSafeguardingContact(widget.sessionId, name, phone);
      _stage = _Stage.showCode;
    });
  }

  Future<void> _unlock() => _run(() async {
        final code = _codeField.text.trim();
        _alerts = await widget.api.safeguardingAlerts(widget.sessionId, code);
        _code = code;
        _codeField.clear();
        _stage = _Stage.open;
      });

  Future<void> _refresh() => _run(() async {
        _alerts = await widget.api.safeguardingAlerts(widget.sessionId, _code);
        _stage = _Stage.open;
      });

  Future<void> _acknowledge(SafeguardingAlert a) => _run(() async {
        await widget.api.acknowledgeSafeguarding(widget.sessionId, a.id, _code);
        _alerts = await widget.api.safeguardingAlerts(widget.sessionId, _code);
      });

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text("Safeguarding"),
        actions: [
          if (_stage == _Stage.open)
            IconButton(onPressed: _refresh, tooltip: "Refresh", icon: const Icon(Icons.refresh)),
        ],
      ),
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 520),
            child: ListView(padding: const EdgeInsets.all(20), children: _content(context)),
          ),
        ),
      ),
    );
  }

  List<Widget> _content(BuildContext context) {
    switch (_stage) {
      case _Stage.loading:
        return const [SizedBox(height: 80), Center(child: CircularProgressIndicator())];
      case _Stage.offline:
        return [
          _text("Could not reach Alora. Check the connection and try again."),
          _button("Try again", _checkStatus),
        ];
      case _Stage.setup:
        return [
          _text("Choose one person to be told if the person using Alora says that someone is hurting them."),
          _text("Pick someone who does not give the daily care, such as a doctor, a social worker or "
              "another relative. The caregiver will not see these messages."),
          _field(_name, "Contact's name"),
          _field(_phone, "Phone number", keyboard: TextInputType.phone),
          ..._errorText(context),
          _button("Save contact", _save),
        ];
      case _Stage.showCode:
        return [
          _text("Write this code down now. It is shown only once, and only the contact should have it."),
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 20),
            child: SelectableText(_code,
                textAlign: TextAlign.center,
                style: const TextStyle(fontSize: 30, fontWeight: FontWeight.bold, letterSpacing: 2)),
          ),
          ..._errorText(context),
          _button("I have written it down", _refresh),
        ];
      case _Stage.locked:
        return [
          _text("Enter your access code to see private messages."),
          _field(_codeField, "Access code", onSubmitted: (_) => _unlock()),
          ..._errorText(context),
          _button("Open", _unlock),
        ];
      case _Stage.open:
        return [
          ..._errorText(context),
          if (_alerts.isEmpty) ...[const SizedBox(height: 60), const Center(child: Text("No private messages"))],
          for (final a in _alerts) _alertCard(context, a),
        ];
    }
  }

  Widget _alertCard(BuildContext context, SafeguardingAlert a) {
    final time = MaterialLocalizations.of(context);
    final when = "${time.formatMediumDate(a.at)}, ${TimeOfDay.fromDateTime(a.at).format(context)}";
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(when, style: Theme.of(context).textTheme.labelLarge),
            const SizedBox(height: 8),
            Text("They said: \u201C${a.patientText}\u201D", style: const TextStyle(fontSize: 18)),
            Align(
              alignment: Alignment.centerRight,
              child: TextButton(
                  onPressed: _busy ? null : () => _acknowledge(a), child: const Text("I am dealing with this")),
            ),
          ],
        ),
      ),
    );
  }

  Widget _text(String s) =>
      Padding(padding: const EdgeInsets.only(bottom: 14), child: Text(s, style: const TextStyle(fontSize: 17)));

  Widget _field(TextEditingController c, String label,
          {TextInputType? keyboard, ValueChanged<String>? onSubmitted}) =>
      Padding(
        padding: const EdgeInsets.only(bottom: 14),
        child: TextField(
          controller: c,
          keyboardType: keyboard,
          onSubmitted: onSubmitted,
          autocorrect: false,
          enableSuggestions: false,
          decoration: InputDecoration(labelText: label, border: const OutlineInputBorder()),
        ),
      );

  List<Widget> _errorText(BuildContext context) => [
        if (_error != null)
          Padding(
            padding: const EdgeInsets.only(bottom: 14),
            child: Text(_error!, style: TextStyle(color: Theme.of(context).colorScheme.error, fontSize: 16)),
          ),
      ];

  Widget _button(String label, VoidCallback onTap) => FilledButton(
        onPressed: _busy ? null : onTap,
        style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(52)),
        child: Text(label, style: const TextStyle(fontSize: 17)),
      );
}
