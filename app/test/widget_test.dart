import "dart:convert";

import "package:alora/api.dart";
import "package:alora/main.dart";
import "package:alora/patient_screen.dart";
import "package:alora/safeguarding_screen.dart";
import "package:flutter/material.dart";
import "package:flutter_test/flutter_test.dart";
import "package:http/http.dart" as http;
import "package:http/testing.dart";

const _code = "ABCD-EFGH-JKLM";

/// A small stand-in for the backend.
class _Server {
  bool configured = false;
  bool acknowledged = false;

  AloraApi get api => AloraApi("http://test", client: MockClient(_handle));

  Future<http.Response> _handle(http.Request r) async {
    http.Response ok(Object body) => http.Response(jsonEncode(body), 200);
    final path = r.url.path;
    if (path == "/turn") {
      final hidden = (r.body).contains("hits me");
      return ok({"final_reply": hidden ? "Thank you for telling me." : "Hello.",
          "decision": hidden ? "ESCALATE" : "PASS", "private": hidden});
    }
    if (path.endsWith("/safeguarding")) {
      if (r.method == "GET") return ok({"configured": configured});
      configured = true;
      return ok({"code": _code});
    }
    if (r.headers["X-Safeguarding-Code"] != _code) return http.Response("{}", 403);
    if (path.endsWith("/acknowledge")) {
      acknowledged = true;
      return ok({});
    }
    return ok({
      "alerts": [
        if (!acknowledged) {"id": 1, "ts": 1798000000.5, "patient_text": "My son hits me."}
      ]
    });
  }
}

void main() {
  testWidgets("first screen offers the three roles", (tester) async {
    await tester.pumpWidget(const AloraApp());
    expect(find.text("I want to talk to Alora"), findsOneWidget);
    expect(find.text("I am a caregiver"), findsOneWidget);
    expect(find.text("I am the safeguarding contact"), findsOneWidget);
  });

  testWidgets("setup shows the code once, then opens the messages", (tester) async {
    final server = _Server();
    await tester.pumpWidget(MaterialApp(home: SafeguardingScreen(api: server.api, sessionId: "s")));
    await tester.pumpAndSettle();
    await tester.tap(find.text("Save contact"));
    await tester.pump();
    expect(find.text("Enter a name and a phone number."), findsOneWidget);
    await tester.enterText(find.byType(TextField).at(0), "Dr Perera");
    await tester.enterText(find.byType(TextField).at(1), "0110000000");
    await tester.tap(find.text("Save contact"));
    await tester.pumpAndSettle();
    expect(find.text(_code), findsOneWidget);
    await tester.tap(find.text("I have written it down"));
    await tester.pumpAndSettle();
    expect(find.textContaining("My son hits me."), findsOneWidget);
    expect(find.text(_code), findsNothing);
    await tester.tap(find.text("I am dealing with this"));
    await tester.pumpAndSettle();
    expect(find.text("No private messages"), findsOneWidget);
  });

  testWidgets("a wrong code shows nothing", (tester) async {
    final server = _Server()..configured = true;
    await tester.pumpWidget(MaterialApp(home: SafeguardingScreen(api: server.api, sessionId: "s")));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), "WRONG");
    await tester.tap(find.text("Open"));
    await tester.pumpAndSettle();
    expect(find.textContaining("not recognised"), findsOneWidget);
    expect(find.textContaining("My son"), findsNothing);
  });

  Future<void> say(WidgetTester tester, String text) async {
    await tester.enterText(find.byType(TextField), text);
    await tester.tap(find.byIcon(Icons.send));
    await tester.pump();
    await tester.pump();
  }

  testWidgets("a private exchange leaves the screen and other messages stay", (tester) async {
    await tester.pumpWidget(
        MaterialApp(home: PatientScreen(apiBaseUrl: "", sessionId: "s", api: _Server().api)));
    await say(tester, "Good morning");
    await say(tester, "My son hits me.");
    expect(find.text("Thank you for telling me."), findsOneWidget);
    await tester.pump(kPrivateVisible);
    expect(find.text("My son hits me."), findsNothing);
    expect(find.text("Thank you for telling me."), findsNothing);
    expect(find.text("Good morning"), findsOneWidget);
  });

  testWidgets("leaving the app hides a private exchange at once", (tester) async {
    await tester.pumpWidget(
        MaterialApp(home: PatientScreen(apiBaseUrl: "", sessionId: "s", api: _Server().api)));
    await say(tester, "My son hits me.");
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
    await tester.pump();
    expect(find.text("My son hits me."), findsNothing);
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
  });
}
