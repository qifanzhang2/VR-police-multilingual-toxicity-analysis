"""Running statistics and alerting, both updated one scored segment at a time."""
import re
from collections import Counter, defaultdict, deque

from vrpolice.models import Alert

STOP_WORDS = frozenset("""
a an the and or but if is are was were be been am to of in on at for with from by as it its this that these
those i me my you your he him his she her we us our they them their what who which do does did not no so
just like oh yeah yes ok okay um uh im its dont get go got going gonna can will would should there here then
""".split())


def tokenize(text):
    return [w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOP_WORDS and len(w) > 1]


class Stats:
    """Per-language segment counts and word counts, split by toxic vs. non-toxic segments."""

    def __init__(self):
        self.total = Counter()
        self.toxic = Counter()
        self.score_sum = Counter()
        self.toxic_words = defaultdict(Counter)
        self.other_words = defaultdict(Counter)
        self.skipped_empty = 0

    def add(self, scored):
        lang = scored.segment.language
        self.total[lang] += 1
        self.score_sum[lang] += scored.toxicity
        words = tokenize(scored.segment.text)
        if scored.is_toxic:
            self.toxic[lang] += 1
            self.toxic_words[lang].update(words)
        else:
            self.other_words[lang].update(words)

    def top_toxic_words(self, language, n=5, min_count=2):
        """Words over-represented in toxic segments.

        Each word gets a ratio: its share of all toxic-segment words divided by its share of all
        non-toxic-segment words, with +1 smoothing so unseen words do not divide by zero. Words common
        in normal chat ("game", "team") get a ratio near 1 and fall below words that mostly appear in
        toxic speech. Returns (word, count_in_toxic_segments, ratio), highest ratio first."""
        toxic, other = self.toxic_words[language], self.other_words[language]
        n_toxic, n_other = sum(toxic.values()), sum(other.values())
        vocab = max(len(set(toxic) | set(other)), 1)
        ranked = []
        for word, count in toxic.items():
            if count < min_count:
                continue
            ratio = ((count + 1) / (n_toxic + vocab)) / ((other[word] + 1) / (n_other + vocab))
            ranked.append((word, count, ratio))
        ranked.sort(key=lambda r: (-r[2], -r[1], r[0]))
        return ranked[:n]

    def summary(self, top_n=5):
        return {lang: {"segments": self.total[lang],
                       "toxic_segments": self.toxic[lang],
                       "toxicity_rate": round(self.toxic[lang] / self.total[lang], 4),
                       "mean_toxicity": round(self.score_sum[lang] / self.total[lang], 4),
                       "top_toxic_words": [{"word": w, "count": c, "ratio": round(r, 2)}
                                           for w, c, r in self.top_toxic_words(lang, n=top_n)]}
                for lang in sorted(self.total)}


class AlertMonitor:
    """Watches each channel's last `window_s` seconds and raises

    * a "toxic_burst" alert when at least `rate_threshold` of the window is toxic (once the window
      holds `min_segments` segments), and
    * a "severe_segment" alert for any single segment scoring `severe_threshold` or more.

    After an alert, the same kind on the same channel is muted for `cooldown_s` seconds, so one burst
    produces one alert instead of one per segment."""

    def __init__(self, window_s=60.0, rate_threshold=0.5, min_segments=5, severe_threshold=0.9, cooldown_s=60.0):
        self.window_s = window_s
        self.rate_threshold = rate_threshold
        self.min_segments = min_segments
        self.severe_threshold = severe_threshold
        self.cooldown_s = cooldown_s
        self.windows = defaultdict(deque)        # channel -> recent ScoredSegments
        self.last_alert = {}                     # (channel, kind) -> time of last alert
        self.alerts = []

    def check(self, scored):
        seg = scored.segment
        window = self.windows[seg.channel]
        window.append(scored)
        while window[0].segment.end < seg.end - self.window_s:      # drop segments older than the window
            window.popleft()

        new = []
        if scored.toxicity >= self.severe_threshold:
            new.append(Alert("severe_segment", seg.channel, seg.language, seg.end, 1.0, len(window)))
        if len(window) >= self.min_segments:
            share = sum(s.is_toxic for s in window) / len(window)
            if share >= self.rate_threshold:
                new.append(Alert("toxic_burst", seg.channel, seg.language, seg.end, round(share, 3), len(window)))

        fired = [a for a in new if self._not_in_cooldown(a)]
        self.alerts.extend(fired)
        return fired

    def _not_in_cooldown(self, alert):
        key = (alert.channel, alert.kind)
        last = self.last_alert.get(key)
        if last is not None and alert.at - last < self.cooldown_s:
            return False
        self.last_alert[key] = alert.at
        return True
