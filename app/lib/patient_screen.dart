import "package:flutter/material.dart";
import "api.dart";

class PatientScreen extends StatefulWidget {
  const PatientScreen({super.key, required this.apiBaseUrl, required this.sessionId});

  final String apiBaseUrl;
  final String sessionId;

  @override
  State<PatientScreen> createState() => _PatientScreenState();
}

class _Message {
  _Message(this.text, this.fromAlora, {this.escalated = false});
  final String text;
  final bool fromAlora;
  final bool escalated;
}

class _PatientScreenState extends State<PatientScreen> {
  late final AloraApi _api = AloraApi(widget.apiBaseUrl);
  final _controller = TextEditingController();
  final _messages = <_Message>[];
  String _language = "en";
  bool _sending = false;

  Future<void> _send() async {
    final text = _controller.text.trim();
    if (text.isEmpty || _sending) return;
    setState(() {
      _messages.add(_Message(text, false));
      _controller.clear();
      _sending = true;
    });
    try {
      final res = await _api.turn(widget.sessionId, text, _language);
      setState(() => _messages.add(_Message(res.reply, true, escalated: res.escalated)));
    } catch (e) {
      setState(() => _messages.add(_Message("Sorry, I could not reach the assistant.", true)));
    } finally {
      setState(() => _sending = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text("Alora"),
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 12),
            child: DropdownButton<String>(
              value: _language,
              underline: const SizedBox.shrink(),
              onChanged: (v) => setState(() => _language = v ?? "en"),
              items: const [
                DropdownMenuItem(value: "en", child: Text("EN")),
                DropdownMenuItem(value: "si", child: Text("සි")),
                DropdownMenuItem(value: "ta", child: Text("த")),
              ],
            ),
          ),
        ],
      ),
      body: Column(
        children: [
          Expanded(
            child: ListView.builder(
              padding: const EdgeInsets.all(12),
              itemCount: _messages.length,
              itemBuilder: (context, i) => _Bubble(_messages[i]),
            ),
          ),
          SafeArea(
            child: Padding(
              padding: const EdgeInsets.all(8),
              child: Row(
                children: [
                  Expanded(
                    child: TextField(
                      controller: _controller,
                      textInputAction: TextInputAction.send,
                      onSubmitted: (_) => _send(),
                      decoration: const InputDecoration(
                        hintText: "Say something",
                        border: OutlineInputBorder(),
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  IconButton.filled(
                    onPressed: _sending ? null : _send,
                    icon: const Icon(Icons.send),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _Bubble extends StatelessWidget {
  const _Bubble(this.message);
  final _Message message;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final bg = message.fromAlora
        ? (message.escalated ? scheme.errorContainer : scheme.secondaryContainer)
        : scheme.primaryContainer;
    return Align(
      alignment: message.fromAlora ? Alignment.centerLeft : Alignment.centerRight,
      child: Container(
        margin: const EdgeInsets.symmetric(vertical: 4),
        padding: const EdgeInsets.all(12),
        constraints: const BoxConstraints(maxWidth: 300),
        decoration: BoxDecoration(color: bg, borderRadius: BorderRadius.circular(16)),
        child: Text(message.text, style: const TextStyle(fontSize: 17)),
      ),
    );
  }
}
