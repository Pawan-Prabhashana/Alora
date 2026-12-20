import "dart:convert";
import "package:http/http.dart" as http;

class AloraApi {
  AloraApi(this.baseUrl);

  final String baseUrl;

  Future<TurnResult> turn(String sessionId, String text, String language) async {
    final res = await http.post(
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
    final res = await http.get(Uri.parse("$baseUrl/sessions/$sessionId/alerts"));
    if (res.statusCode != 200) {
      throw Exception("alerts failed: ${res.statusCode}");
    }
    final data = jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
    return (data["alerts"] as List).map((a) => Alert.fromJson(a)).toList();
  }

  Future<void> acknowledge(int alertId) async {
    final res = await http.post(Uri.parse("$baseUrl/alerts/$alertId/acknowledge"));
    if (res.statusCode != 200) {
      throw Exception("acknowledge failed: ${res.statusCode}");
    }
  }
}

class TurnResult {
  TurnResult({required this.reply, required this.decision, required this.escalated});

  final String reply;
  final String decision;
  final bool escalated;

  factory TurnResult.fromJson(Map<String, dynamic> j) => TurnResult(
        reply: j["final_reply"] as String? ?? "",
        decision: j["decision"] as String? ?? "",
        escalated: j["decision"] == "ESCALATE",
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
