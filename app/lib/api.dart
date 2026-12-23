import "dart:convert";
import "package:http/http.dart" as http;

class AccessDenied implements Exception {}

class AloraApi {
  AloraApi(this.baseUrl, {http.Client? client}) : _http = client ?? http.Client();

  final String baseUrl;
  final http.Client _http;

  Future<TurnResult> turn(String sessionId, String text, String language) async {
    final res = await _http.post(
      Uri.parse("$baseUrl/turn"),
      headers: {"Content-Type": "application/json"},
      body: jsonEncode({"session_id": sessionId, "text": text, "language": language}),
    );
    if (res.statusCode != 200) {
      throw Exception("turn failed: ${res.statusCode}");
    }
    return TurnResult.fromJson(jsonDecode(utf8.decode(res.bodyBytes)));
  }

  Future<List<Alert>> alerts(String sessionId) async {
    final res = await _http.get(Uri.parse("$baseUrl/sessions/$sessionId/alerts"));
    if (res.statusCode != 200) {
      throw Exception("alerts failed: ${res.statusCode}");
    }
    final data = jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
    return (data["alerts"] as List).map((a) => Alert.fromJson(a)).toList();
  }

  Future<void> acknowledge(int alertId) async {
    final res = await _http.post(Uri.parse("$baseUrl/alerts/$alertId/acknowledge"));
    if (res.statusCode != 200) {
      throw Exception("acknowledge failed: ${res.statusCode}");
    }
  }

  Uri _safeguarding(String sessionId, [String path = ""]) =>
      Uri.parse("$baseUrl/sessions/$sessionId/safeguarding$path");

  Map<String, dynamic> _decode(http.Response res) {
    if (res.statusCode == 403) throw AccessDenied();
    if (res.statusCode != 200) throw Exception("request failed: ${res.statusCode}");
    return jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
  }

  Future<bool> safeguardingConfigured(String sessionId) async =>
      _decode(await _http.get(_safeguarding(sessionId)))["configured"] as bool;

  /// Returns the contact's access code. The server never shows it again.
  Future<String> setSafeguardingContact(String sessionId, String name, String phone) async {
    final res = await _http.put(
      _safeguarding(sessionId),
      headers: {"Content-Type": "application/json"},
      body: jsonEncode({"name": name, "phone": phone}),
    );
    return _decode(res)["code"] as String;
  }

  Future<List<SafeguardingAlert>> safeguardingAlerts(String sessionId, String code) async {
    final res = await _http.get(_safeguarding(sessionId, "/alerts"), headers: {"X-Safeguarding-Code": code});
    return (_decode(res)["alerts"] as List)
        .map((a) => SafeguardingAlert.fromJson(a as Map<String, dynamic>))
        .toList();
  }

  Future<void> acknowledgeSafeguarding(String sessionId, int alertId, String code) async {
    _decode(await _http.post(_safeguarding(sessionId, "/alerts/$alertId/acknowledge"),
        headers: {"X-Safeguarding-Code": code}));
  }
}

class TurnResult {
  TurnResult({required this.reply, required this.decision, required this.escalated, required this.isPrivate});

  final String reply;
  final String decision;
  final bool escalated;

  /// The app must not leave this exchange on screen.
  final bool isPrivate;

  factory TurnResult.fromJson(Map<String, dynamic> j) => TurnResult(
        reply: j["final_reply"] as String? ?? "",
        decision: j["decision"] as String? ?? "",
        escalated: j["decision"] == "ESCALATE",
        isPrivate: j["private"] as bool? ?? false,
      );
}

class Alert {
  Alert({required this.id, required this.priority, required this.patientText, required this.categories});

  final int id;
  final String priority;
  final String patientText;
  final List<String> categories;

  factory Alert.fromJson(Map<String, dynamic> j) => Alert(
        id: j["id"] as int,
        priority: j["priority"] as String? ?? "important",
        patientText: j["patient_text"] as String? ?? "",
        categories: ((j["categories"] as List?) ?? const []).map((e) => e.toString()).toList(),
      );
}

class SafeguardingAlert {
  SafeguardingAlert({required this.id, required this.at, required this.patientText});

  final int id;
  final DateTime at;
  final String patientText;

  factory SafeguardingAlert.fromJson(Map<String, dynamic> j) => SafeguardingAlert(
        id: j["id"] as int,
        at: DateTime.fromMillisecondsSinceEpoch(((j["ts"] as num) * 1000).round()),
        patientText: j["patient_text"] as String? ?? "",
      );
}
