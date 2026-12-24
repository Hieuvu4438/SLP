"""Writes the reference list of 02_tong_quan_tai_lieu.md and checks that every [short name] in the text has an entry.

Titles come from the downloaded copies (refs.py). usage: biblio.py [--write]
"""

import json
import re
import sys
from pathlib import Path

DOC = Path("docs/slp_redesign/02_tong_quan_tai_lieu.md")
TITLES = json.loads(Path("outputs/literature/_refs/titles.json").read_text())
R = {
    "SIGNER": "2506.07460", "SEEL": "2611.33588", "MaDiS": "2601.19577", "SOKE": "2411.17799", "SRVQ": "2611.06781", "SeRV": "2609.05742",
    "SignNMFlow": "2609.33339", "SignSparK": "2603.10446", "MV-Sign": "2611.07811", "M3T": "2603.23617", "BLANC": "2610.24109", "LaCRoS": "2612.15280",
    "SignEcho": "2612.20616", "SignFML": "2612.11238", "SIGNTOK": "2611.23944", "Sign Stitching": "2405.07663", "Pose evaluation study": "2510.07453",
    "SignRR": "2608.28568", "Uni-SLTP": "2608.09045", "BackTranslation2.0": "2606.28673", "PIDiffSign": "2607.14836", "PGG-SLT": "2505.15438",
    "VAE design study": "2606.22959", "Progressive Transformers": "2004.14874", "Mixed SIGNals": "2107.11317",
    "Voicebox": "2306.15687", "DiffSinger": "2105.02446", "Shallow Flow Matching": "2505.12226", "Grad-TTS": "2105.06337", "PriorGrad": "2106.06406",
    "CoMoSpeech": "2305.06908", "End-to-End token TTS": "2606.09234", "Tight cascade": "2011.12167", "Over-smoothness in TTS": "2202.13066",
    "Codec latents TTS": "2612.12071", "MegaTTS 3": "2502.18924", "DMOSpeech": "2410.11097", "ZipVoice": "2506.13053", "F5-TTS": "2410.06885",
    "CosyVoice 3": "2505.17589", "IndexTTS 2": "2506.21619",
    "Motion Representation Matters": "2512.04499", "GlobalDiff": "2511.10076", "GestureFAR": "2609.21576", "ContextHands": "2611.34027", "Less Noise": "2611.38246",
    "TalkFlow": "2610.40972", "GestureLSM": "2501.18898", "Image-diffusion motion": "2610.14254", "MOTIF": "2612.28923", "EMAGE": "2401.00374", "MotionRFT": "2603.27185",
    "MoRAE": "2607.29180", "MotionStreamer": "2503.15451", "PASPA": "2610.32373", "RawMo": "2611.32793", "HandX": "2603.28766", "RoKiFlow": "2609.30761",
    "DC-Motion": "2606.14721", "Gesture-token probe": "2610.03765",
    "RAE": "2510.11690", "SD3": "2403.03206", "JiT": "2511.13720", "C2OT": "2503.10636", "PMRF": "2410.00418", "Rectified Flow": "2209.03003", "PrediFlow": "2512.13903", "FewStepRL": "2611.08240",
    "Transcription-quality TTS": ("Feng, Yasuda, Toda. CTC-score-based transcription quality annotation, APSIPA Transactions 15(1):532–555, 2026", "https://www.emerald.com/atsip/article/15/1/532/1394972/"),
    "SignSparK-Retrieval": ("Kho mã nguồn và mô hình text → gloss đã công bố", "https://github.com/JianHe0628/SignSparK_Retrieval"),
    "DirectMotion": ("DirectMotion, bản nộp ICLR 2027 (chưa phản biện; bản tải về trong `outputs/literature/B/local_38995_DirectMotion`)", None),
    "Generative Hand Modeling": ("Generative Hand Modeling, bản nộp ICLR (chưa phản biện; bản tải về trong `outputs/literature/B/local_31106_GHM`)", None),
}
FIX = {"2209.03003": "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow", "2512.13903": "A Flow-Based Prediction-Refinement Framework for Real-Time Human Motion Prediction in Human-Robot Collaboration", "2611.08240": "Fine-tuning Few-step Diffusion Models with Reinforcement Learning", "2305.06908": "One-Step Speech and Singing Voice Synthesis via Consistency Model", "2606.28673": "Linguistically Motivated Metric to Assess Sign Language Production", "2011.12167": "Tight Integrated End-to-End Training for Cascaded Speech Translation", "2602.11861": "A2V-SLP: Alignment-Aware Variational Modeling for Disentangled Sign Language Production", "2412.10117": "CosyVoice 2: Scalable Streaming Speech Synthesis with Large Language Models"}
NOT_REF = {"x", " "}


def line(k):
    v = R[k]
    if isinstance(v, str):
        t = FIX.get(v) or TITLES[v]
        t = re.sub(r"^" + re.escape(k) + r"\s*:\s*", "", t)
        return f"- **{k}** — {t}. [arXiv {v}](https://arxiv.org/abs/{v})"
    return f"- **{k}** — {v[0]}." + (f" [liên kết]({v[1]})" if v[1] else "")


def main(write):
    s = DOC.read_text()
    body = s.split("<!-- refs:begin -->")[0]
    cited = set()
    for m in re.findall(r"\[([^\]\n]+)\](?!\()", body):
        for part in m.split(";"):
            n = re.split(r",| mục | Bảng ", part.strip())[0].strip()
            cited.add(n)
    unknown = sorted(c for c in cited if c not in R)
    print("cited without entry:", unknown)
    used = [k for k in R if k == "Rectified Flow" or re.search(r"(?<![\w-])" + re.escape(k) + r"(?![\w])", body)]  # cited in 03
    print("entries", len(R), "used", len(used), "unused", sorted(set(R) - set(used)))
    if write:
        ref = "\n".join(line(k) for k in sorted(used, key=str.lower))
        s = re.sub(r"<!-- refs:begin -->.*<!-- refs:end -->", lambda _: f"<!-- refs:begin -->\n{ref}\n<!-- refs:end -->", s, flags=re.S)
        DOC.write_text(s)
        print("written", len(used))


if __name__ == "__main__":
    main("--write" in sys.argv)
