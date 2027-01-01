/// Whether [text] holds a run of the context's own terms: the recogniser wrote out the names it was
/// given instead of what was said (Confucius4-R2T2 first-speaker v167, 2027-01-01: 41 terms came back
/// as the transcript, 3 times of 4 on one clip).
///
/// [minRun] different terms in a row. Speech that really lists that many is only transcribed once more
/// without the names, so a wrong "yes" costs time and never words.
bool echoesContext(String text, String? context, {int minRun = 5}) {
  if (context == null) return false;
  final terms = _words(context).toSet();
  if (terms.length < minRun) return false;
  final run = <String>{};
  for (final word in _words(text)) {
    if (!terms.contains(word)) {
      run.clear();
    } else if ((run..add(word)).length >= minRun) {
      return true;
    }
  }
  return false;
}

final _word = RegExp(r'[\p{L}\p{N}][\p{L}\p{N}\p{M}_./-]*', unicode: true);
Iterable<String> _words(String s) =>
    _word.allMatches(s.toLowerCase()).map((m) => m[0]!.replaceFirst(RegExp(r'[./-]+$'), ''));
