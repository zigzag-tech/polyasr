import 'package:mesh_route/mesh_route.dart';

import '../asr_client.dart';

/// Everything the app reads off an engine besides its events. Sent with each event, so the
/// app never asks and never sees an event ahead of the state it belongs to. No server
/// address and no token crosses: only names.
Map<String, Object?> encodeVoiceState(VoiceEngine e, {String? spoolPath}) {
  final session = e.session;
  final endpoint = e.currentEndpoint;
  return {
    'recording': e.isRecording,
    'chunks': e.capturedChunkCount,
    'spool': ?spoolPath,
    if (session != null)
      'session': {
        'dictation': session.dictationId,
        'id': session.sessionId,
        'stop': ?session.stopId,
        'final_seq': session.finalCapturedSeq,
        'transport': session.transport.name,
      },
    if (endpoint != null) 'endpoint': encodeEndpoint(endpoint),
    'final_source': ?e.finalSource,
    'finalize_ms': ?e.finalizeMs,
    'first_partial_ms': ?e.firstPartialMs,
    'transport_ready_ms': ?e.transportReadyMs,
    'speech_onset_ms': ?e.speechOnsetMs,
    'chunk_bytes': ?e.observedChunkBytes,
    'stop_reissue': ?e.stopReissueOutcome,
    'request_id': ?e.requestId,
    if (e.batchDiagnosis case final b?)
      'batch': {
        'kind': b.kind,
        'audio_ms': b.audioMs,
        'bytes': b.bytes,
        'peak': b.peak,
        'rms': b.rms,
        'failure': ?b.failure,
      },
  };
}

class VoiceState implements VoiceSession {
  const VoiceState([this._s = const {}]);

  final Map<String, Object?> _s;
  Map<String, Object?>? get _session => (_s['session'] as Map?)?.cast<String, Object?>();

  bool get recording => _s['recording'] == true;
  int get chunks => _s['chunks'] as int? ?? 0;
  String? get spool => _s['spool'] as String?;
  bool get hasSession => _session != null;
  String? text(String key) => _s[key] as String?;
  int? number(String key) => _s[key] as int?;
  AsrEndpoint? get endpoint =>
      _s['endpoint'] == null ? null : decodeEndpoint((_s['endpoint'] as Map).cast<String, Object?>());
  BatchRecoveryDiagnosis? get batch {
    final b = _s['batch'] as Map?;
    return b == null
        ? null
        : BatchRecoveryDiagnosis(
            kind: b['kind'] as String,
            audioMs: b['audio_ms'] as int,
            bytes: b['bytes'] as int,
            peak: b['peak'] as int,
            rms: b['rms'] as int,
            failure: b['failure'] as String?,
          );
  }

  @override
  String get dictationId => _session!['dictation'] as String;
  @override
  String get sessionId => _session!['id'] as String;
  @override
  String? get stopId => _session!['stop'] as String?;
  @override
  int get finalCapturedSeq => _session!['final_seq'] as int;
  @override
  bool get frontierFrozen => finalCapturedSeq >= 0;
  @override
  TransportState get transport => TransportState.values.byName(_session!['transport'] as String);
}

Map<String, Object?> encodeEndpoint(AsrEndpoint e) =>
    {'id': e.id, 'label': e.label, 'route': e.route, 'priority': e.priority, 'machine': ?e.machine, 'node': ?e.nodeName};

/// Names only: the app shows and reports this endpoint, it never dials it.
AsrEndpoint decodeEndpoint(Map<String, Object?> m) => AsrEndpoint.urls(
      id: m['id'] as String,
      label: m['label'] as String,
      route: m['route'] as String,
      priority: m['priority'] as int,
      machine: m['machine'] as String?,
      nodeName: m['node'] as String?,
      healthUri: Uri(),
      wsUri: Uri(),
      batchUri: Uri(),
    );

Map<String, Object?> encodeRoutes(MeshRouteSnapshot s) => {
      'selected': ?s.selected,
      'picks': s.pickCount,
      'routes': [
        for (final r in s.routes)
          {
            'key': r.key,
            'kind': r.kind.name,
            'priority': r.priority,
            'lan': r.isLan,
            'state': r.state.name,
            'score': ?(r.score?.isFinite ?? false) ? r.score : null,
            'rtt_ms': ?r.rttMs,
            'task_ms': ?r.taskEwmaMs,
            'ok_at': ?r.lastSuccess?.millisecondsSinceEpoch,
            'quarantine_until': ?r.quarantineUntil?.millisecondsSinceEpoch,
            'cooldown_until': ?r.cooldownUntil?.millisecondsSinceEpoch,
            'failures': r.consecutiveFailures,
            'transport_failures': r.consecutiveTransportFailures,
            'sticky': r.stickyQuarantine,
            if (r.payload case final AsrEndpoint e) 'endpoint': encodeEndpoint(e),
          },
      ],
    };

DateTime? _at(Object? ms) => ms == null ? null : DateTime.fromMillisecondsSinceEpoch(ms as int, isUtc: true);

MeshRouteSnapshot decodeRoutes(Map<String, Object?> m) => MeshRouteSnapshot(
      selected: m['selected'] as String?,
      pickCount: m['picks'] as int,
      routes: [
        for (final r in (m['routes'] as List).cast<Map<String, dynamic>>())
          MeshRouteObservation(
            key: r['key'] as String,
            kind: MeshRouteKind.values.byName(r['kind'] as String),
            priority: r['priority'] as int,
            probeHost: '',
            isLan: r['lan'] as bool,
            state: MeshRouteState.values.byName(r['state'] as String),
            score: (r['score'] as num?)?.toDouble(),
            rttMs: r['rtt_ms'] as int?,
            taskEwmaMs: (r['task_ms'] as num?)?.toDouble(),
            lastSuccess: _at(r['ok_at']),
            quarantineUntil: _at(r['quarantine_until']),
            cooldownUntil: _at(r['cooldown_until']),
            consecutiveFailures: r['failures'] as int,
            consecutiveTransportFailures: r['transport_failures'] as int,
            stickyQuarantine: r['sticky'] as bool,
            load: null,
            loadPressure: null,
            loadInFlight: null,
            overdueForRemeasure: false,
            staleProbes: 0,
            payload: r['endpoint'] == null ? null : decodeEndpoint((r['endpoint'] as Map).cast<String, Object?>()),
          ),
      ],
    );
