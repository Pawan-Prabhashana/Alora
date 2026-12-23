import "dart:async";
import "package:flutter/material.dart";
import "api.dart";

class PatientScreen extends StatefulWidget {
  const PatientScreen({super.key, required this.apiBaseUrl, required this.sessionId, this.api});

  final String apiBaseUrl;
  final String sessionId;
  final AloraApi? api;

  @override
  State<PatientScreen> createState() => _PatientScreenState();
}

class _Message {
  _Message(this.text, this.fromAlora, {this.escalated = false});
  final String text;
  final bool fromAlora;
  final bool escalated;
}

/// How long a private exchange stays on screen: long enough to read, short enough that someone
/// who picks up the phone later does not see it.
const kPrivateVisible = Duration(seconds: 60);

class _PatientScreenState extends State<PatientScreen> with WidgetsBindingObserver {
  late final AloraApi _api = widget.api ?? AloraApi(widget.apiBaseUrl);
  final _private = <_Message>{};
  Timer? _hideTimer;
  final _controller = TextEditingController();
  final _messages = <_Message>[];
  String _language = "en";
  bool _sending = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _hideTimer?.cancel();
    _controller.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state != AppLifecycleState.resumed) _hidePrivate();
  }

  void _hidePrivate() {
    _hideTimer?.cancel();
    if (_private.isEmpty) return;
    setState(() {
      _messages.removeWhere(_private.contains);
      _private.clear();
    });
  }

  Future<void> _send() async {
    final text = _controller.text.trim();
    if (text.isEmpty || _sending) return;
    final said = _Message(text, false);
    setState(() {
      _messages.add(said);
      _controller.clear();
      _sending = true;
    });
    try {
      final res = await _api.turn(widget.sessionId, text, _language);
      if (!mounted) return;
      // A private reply is not tinted, so it looks like any other message.
      final reply = _Message(res.reply, true, escalated: res.escalated && !res.isPrivate);
      setState(() => _messages.add(reply));
      if (res.isPrivate) {
        _private.addAll([said, reply]);
        _hideTimer?.cancel();
        _hideTimer = Timer(kPrivateVisible, _hidePrivate);
      }
    } catch (e) {
      if (mounted) setState(() => _messages.add(_Message("Sorry, I could not reach the assistant.", true)));
    } finally {
      if (mounted) setState(() => _sending = false);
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
