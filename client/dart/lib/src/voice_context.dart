/// What an app knows about the words likely to be spoken into it (docs/voice-context.md).
class VoiceContext {
  const VoiceContext({this.terms = const [], this.text = ''});

  /// Names and jargon, the most likely first.
  final List<String> terms;

  /// Text around the box, newest last. The voice process picks the unusual words out of it.
  final String text;

  Map<String, Object?> encode() => {
        if (terms.isNotEmpty) 'terms': terms,
        if (text.isNotEmpty) 'text': text,
      };

  /// Any program of this user may be on the other end: wrong types are dropped and the
  /// sizes are cut to what can be used.
  factory VoiceContext.decode(Map<String, Object?> m) {
    final terms = m['terms'], text = m['text'];
    return VoiceContext(
      terms: [
        if (terms is List)
          for (final t in terms.whereType<String>().take(maxTerms))
            if (t.trim().isNotEmpty && t.length <= maxTermLength) t.trim(),
      ],
      text: text is! String
          ? ''
          : text.length <= maxText
              ? text
              : text.substring(text.length - maxText),
    );
  }

  static const maxTerms = 80, maxTermLength = 60, maxText = 20000;
}
