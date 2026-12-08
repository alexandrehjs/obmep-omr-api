import base64
import io
import os
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.omr_reader import ler_codigo_barras, ler_respostas

CARACTERES_GABARITO_VALIDOS = set("ABCDE-")


def validar_gabarito(gabarito: Optional[str]) -> Optional[List[str]]:
    """Valida e normaliza o gabarito de 20 questões (letras A-E ou '-' para questão anulada)."""
    if gabarito is None:
        return None
    limpo = "".join(gabarito.split()).upper()
    if not limpo:
        return None
    if len(limpo) != 20:
        raise ValueError(f"O gabarito deve ter exatamente 20 caracteres (recebido: {len(limpo)}).")
    invalidos = sorted(set(limpo) - CARACTERES_GABARITO_VALIDOS)
    if invalidos:
        raise ValueError(f"Caracteres inválidos no gabarito: {invalidos}. Use apenas A, B, C, D, E ou '-'.")
    return list(limpo)


def decodificar_imagem_segura(raw_bytes: bytes, max_bytes: int) -> np.ndarray:
    """Decodifica bytes de upload respeitando limite de tamanho e orientação EXIF da câmera."""
    if not raw_bytes:
        raise ValueError("Arquivo vazio.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Arquivo excede o limite máximo de {max_bytes // (1024 * 1024)} MB.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            rgb = np.array(pil_img.convert("RGB"))
            img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError):
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Não foi possível decodificar a imagem. Envie JPG, PNG ou WEBP válido.")

    h, w = img_bgr.shape[:2]
    if h < 100 or w < 100:
        raise ValueError(f"Resolução insuficiente ({w}x{h} px). O cartão deve ter ao menos 100x100 px.")

    return img_bgr


def _codificar_jpeg_base64(img_bgr: Optional[np.ndarray], qualidade: int = 85) -> Optional[str]:
    if img_bgr is None or img_bgr.size == 0:
        return None
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), qualidade])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _caixas(res, nome: str, min_conf: float = 0.25) -> List[Tuple[float, List[int]]]:
    b = res.boxes
    if b is None or len(b) == 0:
        return []
    achadas = [
        (float(p), [int(v) for v in xy])
        for c, p, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())
        if res.names[int(c)] == nome and float(p) >= min_conf
    ]
    return sorted(achadas, reverse=True)


def _recortar(img: np.ndarray, caixa: List[int], margem: float = 0.05) -> np.ndarray:
    x0, y0, x1, y1 = caixa
    h, w = img.shape[:2]
    mx, my = int((x1 - x0) * margem), int((y1 - y0) * margem)
    return img[max(0, y0 - my) : min(h, y1 + my), max(0, x0 - mx) : min(w, x1 + mx)]


def anonimizar_lgpd(
    img_bgr: np.ndarray,
    res_yolo,
    classes: Tuple[str, ...] = ("personal_data", "sign"),
    min_conf: float = 0.25,
) -> Tuple[np.ndarray, bool]:
    """Cobre dados pessoais e assinatura com tarja preta (conformidade LGPD)."""
    out = img_bgr.copy()
    aplicado = False
    h, w = out.shape[:2]
    for nome in classes:
        for _, (x0, y0, x1, y1) in _caixas(res_yolo, nome, min_conf):
            cv2.rectangle(
                out,
                (max(0, x0), max(0, y0)),
                (min(w, x1), min(h, y1)),
                (0, 0, 0),
                -1,
            )
            aplicado = True
    return out, aplicado


def corrigir_questoes(detalhes: List[dict], gabarito: List[str]) -> dict:
    """Calcula acertos, erros, brancos, anuladas e pendentes de revisão."""
    acertos = erros = brancos = anuladas = pendentes = 0
    for res, certa in zip(detalhes, gabarito):
        if certa == "-":
            anuladas += 1
            continue
        if res["status"] == "ok":
            if res["resposta"] == certa:
                acertos += 1
            else:
                erros += 1
        elif res["status"] == "branco":
            brancos += 1
        else:
            pendentes += 1
    return {
        "acertos": int(acertos),
        "erros": int(erros),
        "brancos": int(brancos),
        "anuladas": int(anuladas),
        "pendentes_revisao": int(pendentes),
        "nota_maxima_possivel": int(acertos + pendentes),
    }


class OMRPipelineService:
    """Serviço thread-safe que encapsula YOLO26n + OMR + Código de Barras + LGPD."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self._lock = threading.Lock()
        self.modelo = None
        self.dispositivo = "cpu"
        self.classes = {}

    def carregar_modelo(self) -> None:
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Arquivo de pesos YOLO não encontrado em '{self.model_path}'. "
                "Copie o 'best_custom.pt' para esse caminho ou defina OMR_MODEL_PATH."
            )
        import torch
        from ultralytics import YOLO

        self.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        self.modelo = YOLO(self.model_path)
        self.modelo.to(self.dispositivo)
        self.classes = {int(k): str(v) for k, v in self.modelo.names.items()}

    @property
    def pronto(self) -> bool:
        return self.modelo is not None

    def processar_imagem(
        self,
        img_bgr: np.ndarray,
        nome_arquivo: str,
        gabarito: Optional[List[str]] = None,
        conf: float = 0.25,
        incluir_imagens: bool = True,
    ) -> dict:
        if not self.pronto:
            raise RuntimeError("Modelo YOLO não está carregado no servidor.")

        t0 = time.perf_counter()

        # Inferência única protegida por lock para segurança sob requisições concorrentes
        with self._lock:
            res = self.modelo.predict(img_bgr, conf=conf, imgsz=640, verbose=False)[0]

        motivos: List[str] = []
        detalhes = None
        respostas = None
        respostas_string = None
        nota = None
        info = None
        vis_revisao = None

        # 1) Leitura das bolhas na região answer_region (em resolução original)
        ans = _caixas(res, "answer_region", conf)
        if not ans:
            motivos.append("answer_region não detectada")
        else:
            if len(ans) > 1:
                motivos.append("mais de uma answer_region detectada (usada a de maior confiança)")
            try:
                recorte_ans = _recortar(img_bgr, ans[0][1], margem=0.05)
                detalhes, vis_revisao, info = ler_respostas(recorte_ans)
                respostas = [d["resposta"] for d in detalhes]
                respostas_string = "".join(x or "-" for x in respostas)

                if info["revisar_folha"]:
                    motivos.append(
                        "grade de bolhas pouco confiável (foto inclinada, borrada ou de baixa resolução)"
                    )
                n_pend = sum(d["status"] in ("ambigua", "multipla") for d in detalhes)
                if n_pend:
                    motivos.append(f"{n_pend} questão(ões) ambígua(s)/múltipla(s)")
                if gabarito is not None:
                    nota = corrigir_questoes(detalhes, gabarito)
            except ValueError as exc:
                motivos.append(f"leitura das bolhas falhou: {exc}")

        # 2) Leitura do código de barras do aluno (antes de qualquer tarja LGPD)
        codigo = None
        for _, caixa in _caixas(res, "sheet_id_region", conf)[:1]:
            codigo = ler_codigo_barras(_recortar(img_bgr, caixa, margem=0.10))
        if codigo is None:
            codigo = ler_codigo_barras(img_bgr)
        if codigo is None:
            motivos.append("código de barras do aluno não lido (digitar na revisão)")

        # 3) Anonimização LGPD (cobre personal_data e sign com tarja preta)
        img_anon, lgpd_ok = anonimizar_lgpd(img_bgr, res, min_conf=conf)
        if not lgpd_ok:
            motivos.append("regiões de dados pessoais/assinatura não detectadas para tarja LGPD")

        tempo_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "arquivo": nome_arquivo,
            "codigo_aluno": codigo,
            "respostas_string": respostas_string,
            "respostas": respostas,
            "detalhes": detalhes,
            "nota": nota,
            "info": info,
            "revisar": bool(motivos),
            "motivos_revisao": motivos,
            "lgpd_anonimizado": lgpd_ok,
            "tempo_ms": tempo_ms,
            "imagem_revisao_base64": _codificar_jpeg_base64(vis_revisao) if incluir_imagens else None,
            "imagem_anonimizada_base64": _codificar_jpeg_base64(img_anon) if incluir_imagens else None,
        }