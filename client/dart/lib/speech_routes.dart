/// Where the speech servers are: fetch the hub's list, turn it into endpoints, and
/// refresh it before it expires. Used by the app, the headless client and the voice
/// process. Where a list is kept between runs is each one's own business.
library;

export 'src/speech_route_flight.dart';
export 'src/speech_route_refresh.dart';
export 'src/speech_route_resolver.dart';
export 'src/speech_route_words.dart';
