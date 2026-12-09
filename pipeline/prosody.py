"""Интонация и темп озвучки: правится только вопрос и общая скорость речи.

У модели ровно одна мелодия на любую фразу: высоко в начале и длинный спуск,
поэтому «Нужен сервис?» звучал утверждением. Здесь её собственный план тона
правится минимально и только для предложений с «?» на конце: ударный гласный
последнего слова поднимается и держится — слышен вопрос. План подаётся через
родной вход модели (gt_pitch), поэтому готовый звук не сдвигается по высоте
и не растягивается — голос остаётся своим.

Темп задаётся родным коэффициентом длительностей модели (durs_rate), а не
time-stretch: длительности режутся до синтеза, высота и тембр не меняются.
Множитель один для всей фразы, поэтому относительная ритмика (ударения,
долгота ударного гласного в вопросе) сохраняется.
"""
import re

import numpy as np
import torch

VERSION = 5                      # версия режиссуры: изменилась — кэш озвучки пересобирается
VOWELS = set("аееёиоуыэюя")
_WORD = re.compile(r"[а-яёa-z][а-яёa-z+]*", re.IGNORECASE)
_SILENT = set("~_|!,.:;?–…- ")
PEAK = 5.0         # ударный гласный последнего слова вопроса, полутонов от средней высоты голоса
POST = 1.5         # спад на каждый безударный гласный после него
TAIL = -1.0        # лёгкий спад на согласных после последнего гласного
RATE = 0.8         # ударный гласный удлинняется — подъём успевает прозвучать


def _words(chars):
    """Слова как списки номеров символов; '+' (знак ударения) в слово не входит."""
    words, cur = [], []
    for i, ch in enumerate(chars):
        if ch.isalpha() or ch == "+":
            cur.append(i)
        elif cur:
            words.append([j for j in cur if chars[j] != "+"])
            cur = []
    if cur:
        words.append([j for j in cur if chars[j] != "+"])
    return words


def _question_plan(chars, predicted, coef):
    """План вопроса: собственный план модели, где последнее слово поднимается.
    Возвращает (тон для каждого символа, номер ударного гласного или None)."""
    words = [w for w in _words(chars) if any(chars[j] in VOWELS for j in w)]
    if not words:
        return np.asarray(predicted, np.float64), None
    idx = words[-1]
    vs = [j for j in idx if chars[j] in VOWELS]
    k = next((m for m, j in enumerate(vs) if chars[j - 1] == "+"), 0)   # '+' стоит перед ударным
    s, pre, post = vs[k], vs[:k], vs[k + 1:]

    def st_of(i):                       # план модели в полутонах от средней высоты голоса
        return 12 * np.log2(1 + min(max(predicted[i] / coef, -0.5), 4.0))

    anchor = max((i for i in range(idx[0]) if chars[i] in VOWELS), default=None)
    start = st_of(anchor) if anchor is not None else (st_of(pre[0]) if pre else 0.0)
    st = {anchor: start} if anchor is not None else {}
    for m, j in enumerate(pre, 1):      # безударные до ударного: разгон к подъёму
        st[j] = start + (PEAK - start) * m / (k + 1)
    st[s] = PEAK
    for m, j in enumerate(post, 1):     # после ударного высота держится
        st[j] = PEAK - POST * m

    def tone(x):
        return coef * (2 ** (x / 12) - 1)

    pitch = np.array(predicted, dtype=np.float64, copy=True)
    touched = {j for j in st if j != anchor}
    for j in touched:
        pitch[j] = tone(min(max(st[j], -5.0), 5.5))
    keys = sorted(st)
    for a, b in zip(keys, keys[1:]):    # согласные между гласными скользят от тона к тону
        for i in range(a + 1, b):
            if chars[i] not in _SILENT:
                pitch[i] = tone(st[a] + (st[b] - st[a]) * (i - a) / (b - a))
    last = max(touched) if touched else keys[-1]
    trail = [i for i in range(last + 1, len(chars)) if chars[i].isalpha()]
    for m, i in enumerate(trail, 1):
        pitch[i] = tone(st[last] + TAIL * m / len(trail))
    return pitch, s


def _render(model, text, speaker, sample_rate, rate, question, ssml=False):
    """Синтез одного предложения: путь apply_tts целиком, но со своим темпом и,
    для вопроса, с поднятым планом тона на ударном гласном последнего слова.
    Если ssml=True, разметка <prosody pitch> задаёт интонацию — gt_pitch
    не перекрывается, и модель сохраняет свой естественный вопросный подъём."""
    package = model.packages[0]
    speaker_ids, model_id = package.get_speakers(speaker)
    sentences, _clean, breaks, rates, pitches, sp_ids = package.prepare_tts_model_input(
        text, ssml=ssml, speaker_ids=speaker_ids)
    if ssml:
        question = "".join(_clean).rstrip().endswith("?")
    if not package.q_model_unpacked:
        torch._C._jit_set_profiling_mode(False)
        package.unpack_q_model()
        package.q_model_unpacked = True
    with torch.no_grad():
        sequence, symb_durs, durs_rate, pitch_coefs = package.merge_batch_model(
            sentences, breaks, rates, pitches,
            put_accent=True, put_stress_homo=True, put_yo=True, put_yo_homo=True, stress_single_vowel=True)
        sequence, sp_ids = sequence.to(package.device), sp_ids.to(package.device)
        core = package.models[model_id]
        durs_rate = durs_rate.clone()
        args = dict(sequence=sequence, speaker_ids=sp_ids, sr=sample_rate, symb_durs=symb_durs,
                    pitch_coefs=pitch_coefs.to(package.device), device=str(package.device))
        if question:
            chars = "".join(package.id_to_symbol[i] for i in sequence[0].tolist())
            predicted = core.pitch_predictor(sequence, sp_ids, None, 1.0)[0, 0].cpu().numpy()
            pitch, s = _question_plan(chars, predicted, float(core.mean_std_coef[sp_ids]))
            if s is not None:
                durs_rate.view(-1)[s] = RATE
            if not ssml:                     # SSML: план тона задаётся тегами <prosody>, модель
                args["gt_pitch"] = torch.tensor(pitch, dtype=torch.float32).view(1, 1, len(chars))
        if rate != 1.0:
            durs_rate = durs_rate * rate
        args["durs_rate"] = durs_rate.to(package.device)
        out, _out_add = core(**args)
    if type(out) == tuple:
        out = package.wrapped_jit_v(out, sample_rate)
    return np.asarray(out.detach().cpu().numpy(), dtype=np.float32).reshape(-1)


def speak(model, text, speaker, sample_rate=48000, rate=1.0):
    """Синтезирует одно предложение. Вопрос (кончается на «?») — с подъёмом,
    остальное — собственной мелодией модели. rate > 1 быстрее, < 1 медленнее;
    меняются только длительности, высота и тембр остаются своими.
    Если текст начинается с <speak>, он передаётся модели как SSML."""
    if not 0.8 <= rate <= 1.5:
        raise ValueError(f"voice.rate={rate}: допустимо 0.8–1.5")
    is_ssml = text.strip().startswith("<speak>")
    return _render(model, text, speaker, sample_rate, rate, text.rstrip().endswith("?"), ssml=is_ssml)
