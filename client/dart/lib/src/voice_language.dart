/// The desktop voice process speaks English, or Chinese where the system does. Logs, codes and
/// reports stay English: they are read by us.
library;

/// Set once at start by `tool/voice_host.dart`. The Benchday app never sets it.
bool voiceInChinese = false;

/// [language]: a system language or locale name, such as `zh-Hans-CN`, `zh_CN.UTF-8` or `en-US`.
bool isChineseLanguage(String language) => RegExp(r'^zh([-_.@]|$)', caseSensitive: false).hasMatch(language);

String voiceText(String english, String chinese) => voiceInChinese ? chinese : english;
