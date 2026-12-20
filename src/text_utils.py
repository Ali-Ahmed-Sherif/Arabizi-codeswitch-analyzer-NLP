"""Text utilities shared by all notebooks: social-media cleaning, script detection,
Arabic spelling cleanup and dialect markers. Pure Python, no model code."""
import re

# ---------------------------------------------------------------- regexes
URL = re.compile(r'https?://\S+|www\.\S+')
MENTION = re.compile(r'@\w+')
HASHTAG = re.compile(r'#(\w+)')
AR = re.compile(r'[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]')
LAT = re.compile(r'[A-Za-z]')
FRANCO = re.compile(r"^(?=.*[A-Za-z])(?=.*[2357])[A-Za-z2357']{2,}$")   # letters + one of 2/3/5/7

DIACRITICS = re.compile(r'[\u064B-\u0652\u0670]')   # harakat, tanween, shadda, sukun, dagger alef
TATWEEL = '\u0640'


# ---------------------------------------------------------------- social-media cleaning
def clean_social(text):
    """Replace URLs by <url> and @mentions by <user>, keep hashtag words ('#a_b' -> 'a b'),
    turn line breaks into spaces. Emoji, punctuation and negation words are kept untouched."""
    t = URL.sub(' <url> ', text)
    t = MENTION.sub(' <user> ', t)
    t = HASHTAG.sub(lambda m: ' ' + m.group(1).replace('_', ' ') + ' ', t)
    t = re.sub(r'\s+', ' ', t)          # also removes \n and \r
    return t.strip()


def norm_key(text):
    """Key for duplicate detection only (lowercase, collapsed whitespace)."""
    return re.sub(r'\s+', ' ', text.lower()).strip().strip('"')


# ---------------------------------------------------------------- script detection
def script_mix(text):
    """'arabic only' / 'latin only' / 'mixed' / 'no letters', ignoring URLs and @mentions."""
    t = MENTION.sub(' ', URL.sub(' ', text))
    a, l = bool(AR.search(t)), bool(LAT.search(t))
    return 'mixed' if a and l else 'arabic only' if a else 'latin only' if l else 'no letters'


def self_translation(text):
    """Heuristic flag: an Arabic-only part and a Latin-only part (split at line breaks), each >= 4 words,
    lengths within a factor 2.5 -> the comment probably contains its own translation. Imprecise: flag only."""
    parts = [p.strip() for p in re.split(r'\n+', text) if p.strip()]
    ar = sum(len(p.split()) for p in parts if script_mix(p) == 'arabic only')
    la = sum(len(p.split()) for p in parts if script_mix(p) == 'latin only')
    return ar >= 4 and la >= 4 and max(ar, la) / min(ar, la) <= 2.5


def franco_tokens(text):
    t = MENTION.sub(' ', URL.sub(' ', text))
    return [w for w in re.findall(r"[A-Za-z0-9']+", t) if FRANCO.match(w)]


# ---------------------------------------------------------------- spelling cleanup
def arabic_cleanup(word):
    """Unify Arabic spelling variants: أ/إ/آ->ا, ى->ي, ة->ه, drop diacritics and tatweel,
    and shorten letters repeated 3+ times to one (جداااا -> جدا)."""
    w = DIACRITICS.sub('', word).replace(TATWEEL, '')
    w = re.sub('[أإآ]', 'ا', w).replace('ى', 'ي').replace('ة', 'ه')
    return re.sub(r'(.)\1{2,}', r'\1', w)


def franco_cleanup(word):
    """Lowercase and shorten Latin letters repeated 3+ times to two (gedaaaan -> gedaan)."""
    return re.sub(r'(.)\1{2,}', r'\1\1', word.lower())


# ---------------------------------------------------------------- dialect markers (rough)
EGY = {'ezay', 'ezzay', 'izay', '3ayez', '3ayz', '3awz', '3awez', 'delwa2ty', 'dlwa2ty', 'delwa2ti', 'dlw2ty',
       'keda', 'kda', 'kida', 'msh', 'mesh', 'ba2a', 'b2a', '7aga', '7aaga', '3ashan', '3shan', 'ashan', 'leh',
       'awi', '2awi', 'awy', '2awy', 'bta3', 'bta3t', 'fen', 'feen', 'gamed', 'gamda', 'dah', 'deh'}
LEV = {'kif', 'kef', 'keef', 'kifak', 'kifik', 'shu', 'shou', 'sho', 'hala2', 'halla2', 'bdna', 'badna', 'bde',
       'baddi', 'bade', 'hek', 'heik', 'hayk', 'hayda', 'hayde', 'mnih', 'mne7', 'kteer', 'ktir', '3am', 'lesh',
       'leish', 'shi', 'ba3ref', 'halla', 'yalli'}


def dialect_marker(tokens, tags):
    """egyptian / levantine / both / none, from marker words among arabizi tokens (rough estimate)."""
    toks = {t.lower() for t, g in zip(tokens, tags) if g == 'arabizi'}
    e, l = bool(toks & EGY), bool(toks & LEV)
    return 'both' if e and l else 'egyptian' if e else 'levantine' if l else 'none'


# ---------------------------------------------------------------- English written in Arabic letters (task 2)
# Common English loanwords written in Arabic script on Egyptian social media. Keys are spelling-cleaned
# (arabic_cleanup), so ة/ه and أ/ا variants all match. Ambiguous forms (e.g. كول = "cool" or "eat!") are left out.
ARABIC_SCRIPT_ENGLISH = {
    'لايك': 'like', 'لايكات': 'likes', 'ديسلايك': 'dislike', 'فيديو': 'video', 'فيديوهات': 'videos', 'شير': 'share',
    'سبسكرايب': 'subscribe', 'بليز': 'please', 'اوكي': 'ok', 'سوري': 'sorry', 'ثانكس': 'thanks', 'يوتيوب': 'youtube',
    'فيسبوك': 'facebook', 'انستجرام': 'instagram', 'انستا': 'insta', 'تيك': 'tik', 'لايف': 'live', 'بوست': 'post',
    'كومنت': 'comment', 'كومنتات': 'comments', 'فانز': 'fans', 'تريند': 'trend', 'برفكت': 'perfect', 'نايس': 'nice',
    'كيوت': 'cute', 'باي': 'bye', 'هاي': 'hi', 'ماتش': 'match', 'تيم': 'team', 'كابتن': 'captain', 'موبايل': 'mobile',
    'لابتوب': 'laptop', 'سيلفي': 'selfie', 'ستوري': 'story', 'تشات': 'chat', 'براند': 'brand', 'اونلاين': 'online',
    'ميكب': 'makeup', 'بلوجر': 'blogger', 'فلوجر': 'vlogger', 'ريفيو': 'review', 'بروفايل': 'profile', 'لينك': 'link',
}


def arabic_script_english(word):
    """English word written in Arabic letters -> its English form, else None (e.g. 'لايك' -> 'like')."""
    return ARABIC_SCRIPT_ENGLISH.get(arabic_cleanup(word))
