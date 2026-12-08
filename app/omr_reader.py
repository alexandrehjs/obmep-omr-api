# -*- coding: utf-8 -*-
"""
omr_reader.py — leitura das marcações do cartão-resposta OBMEP (20 questões x 5 alternativas).

Entrada : recorte (BGR, numpy) da região `answer_region` detectada pelo YOLO.
Saída   : lista de 20 dicts {questao, resposta, status, preenchimento} + imagem de revisão + info.

Estrutura do cartão: cada COLUNA é uma questão (1..20) e cada LINHA é uma alternativa (A..E).
Status: ok | branco | multipla | ambigua   ("ambigua" e "multipla" vão para a fila de revisão).
"""
import cv2
import numpy as np

N_Q, N_ALT, ALTS = 20, 5, "ABCDE"


# ----------------------------------------------------------------- pré-processamento
def _normalizar(gray):
    """Divide pela iluminação estimada: papel ~255 em qualquer parte do recorte."""
    h, w = gray.shape
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = int(max(5, min(51, h / 12))) | 1
    bg = cv2.resize(cv2.medianBlur(small, k), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, bg, scale=255)


def _candidatos(norm, thr=217):
    """Centros de objetos circulares (contorno impresso das bolhas e marcas preenchidas)."""
    bw = (norm < thr).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obj = []
    for c in cnts:
        a = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if a < 12 or not 0.7 <= w / h <= 1.4:
            continue
        circ = 4 * np.pi * a / (cv2.arcLength(c, True) ** 2 + 1e-9)
        if circ >= 0.55:
            obj.append((x + w / 2, y + h / 2, (w + h) / 2))
    if len(obj) < 20:
        raise ValueError("Poucas bolhas detectadas: recorte errado ou imagem ruim")
    obj = np.array(obj)
    d = np.median(obj[:, 2])
    obj = obj[(obj[:, 2] > 0.6 * d) & (obj[:, 2] < 1.7 * d)]
    return obj, float(np.median(obj[:, 2]))


def _grupos_1d(v, n, gap):
    """Agrupa valores 1D em n grupos (quebra nos maiores vazios); descarta grupos espúrios."""
    idx = np.argsort(v)
    s = v[idx]
    cortes = np.where(np.diff(s) > gap)[0]
    grupos = np.split(idx, cortes + 1)
    while len(grupos) > n:                      # sobras: remove o grupo com menos membros
        grupos.pop(int(np.argmin([len(g) for g in grupos])))
    return [v[g].mean() for g in grupos]


def _estimar_angulo(P, d):
    """Inclinação das linhas (graus) pelo perfil de projeção: nas linhas alinhadas, os centros se concentram."""
    melhor, ang_ok = -1.0, 0.0
    for ang in np.arange(-10.0, 10.01, 0.25):
        t = np.deg2rad(ang)
        y = P[:, 1] * np.cos(t) - P[:, 0] * np.sin(t)
        bins = max(2, int((y.max() - y.min()) / (0.15 * d)) + 1)
        score = (np.histogram(y, bins=bins)[0].astype(float) ** 2).sum()
        if score > melhor:
            melhor, ang_ok = score, float(ang)
    return ang_ok


def _ajustar_grade(obj, d):
    """Estima a grade 20x5 (rotação/inclinação incluídas) por mínimos quadrados.
    Retorna origem, vetor de coluna u, vetor de linha v, ângulo e matriz 5x20 de cobertura dos nós."""
    P = obj[:, :2]
    ang = _estimar_angulo(P, d)
    t = np.deg2rad(ang)
    R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])   # gira p/ alinhar as linhas
    Q = P @ R.T
    cx = _grupos_1d(Q[:, 0], N_Q, gap=1.0 * d)
    cy = _grupos_1d(Q[:, 1], N_ALT, gap=0.6 * d)
    if len(cx) < N_Q or len(cy) < N_ALT:        # fallback: espaçamento uniforme entre os extremos
        cx = np.linspace(Q[:, 0].min(), Q[:, 0].max(), N_Q)
        cy = np.linspace(Q[:, 1].min(), Q[:, 1].max(), N_ALT)
    cx, cy = np.array(cx), np.array(cy)
    o = R.T @ np.array([cx[0], cy[0]])
    u = R.T @ np.array([(cx[-1] - cx[0]) / (N_Q - 1), 0.0])
    v = R.T @ np.array([0.0, (cy[-1] - cy[0]) / (N_ALT - 1)])
    for _ in range(3):                          # refinamento afim: pos = o + j*u + i*v
        M = np.stack([u, v], axis=1)
        ij = np.rint(np.linalg.solve(M, (P - o).T).T)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < N_Q) & (ij[:, 1] >= 0) & (ij[:, 1] < N_ALT)
        A = np.column_stack([np.ones(ok.sum()), ij[ok, 0], ij[ok, 1]])
        sol, *_ = np.linalg.lstsq(A, P[ok], rcond=None)
        o, u, v = sol[0], sol[1], sol[2]
    def cobertura(origem):
        """Matriz 5x20 booleana: o nó da grade tem uma bolha detectada a menos de 0.4*d?"""
        nos = np.array([origem + j * u + i * v for i in range(N_ALT) for j in range(N_Q)])
        dist = np.sqrt(((nos[:, None, :] - P[None, :, :]) ** 2).sum(-1)).min(axis=1)
        return (dist < 0.4 * d).reshape(N_ALT, N_Q)

    # corrige deslocamento de 1-2 linhas/colunas (ex.: grupo espúrio escolhido no lugar de uma linha real)
    melhor = (-1.0, 0, 0)
    for di in range(-2, 3):
        for dj in range(-2, 3):
            c = cobertura(o + dj * u + di * v).mean()
            if c > melhor[0] + 1e-9 or (abs(c - melhor[0]) < 1e-9 and abs(di) + abs(dj) < abs(melhor[1]) + abs(melhor[2])):
                melhor = (c, di, dj)
    o = o + melhor[2] * u + melhor[1] * v
    return o, u, v, ang, cobertura(o)


# ----------------------------------------------------------------- leitura
def ler_respostas(recorte_bgr, piso_contraste=0.22):
    """Lê as 20 questões. Retorna (resultados, imagem_de_revisao, info).
    info = {angulo, cobertura_grade, revisar_folha}; revisar_folha=True => mandar a folha inteira p/ revisão."""
    gray = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2GRAY)
    norm = _normalizar(gray)
    obj, d = _candidatos(norm)
    o, u, v, ang, cob = _ajustar_grade(obj, d)

    escuro = 1.0 - norm.astype(np.float32) / 255.0
    r = 0.30 * d
    yy, xx = np.mgrid[0:norm.shape[0], 0:norm.shape[1]]
    fill = np.zeros((N_ALT, N_Q), np.float32)
    centros = {}
    for i in range(N_ALT):
        for j in range(N_Q):
            cx, cy = o + j * u + i * v
            centros[(i, j)] = (cx, cy)
            m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
            fill[i, j] = escuro[m].mean() if m.any() else 0.0

    rel = fill - np.median(fill)                         # tira a "tinta" de fundo (letra + contorno)
    T = max(piso_contraste, 0.5 * np.percentile(rel, 95))

    resultados = []
    for j in range(N_Q):
        col = rel[:, j]
        marcadas = np.where(col > T)[0]
        ordem = np.sort(col)[::-1]
        if len(marcadas) == 0:
            status, resp = ("ambigua" if ordem[0] > 0.6 * T else "branco"), None
        elif len(marcadas) == 1:
            status = "ambigua" if ordem[1] > 0.6 * T else "ok"
            resp = ALTS[marcadas[0]]
        else:
            status, resp = "multipla", None
        resultados.append({
            "questao": j + 1,
            "resposta": resp,
            "status": status,
            "preenchimento": {a: round(float(col[k]), 2) for k, a in enumerate(ALTS)},
        })

    # imagem de revisão (RF07): verde=ok, vermelho=múltipla, laranja=ambígua, cinza=branco
    cores = {"ok": (0, 170, 0), "multipla": (0, 0, 220), "ambigua": (0, 140, 255), "branco": (150, 150, 150)}
    vis = recorte_bgr.copy()
    for j, res in enumerate(resultados):
        for i in range(N_ALT):
            cx, cy = centros[(i, j)]
            ativo = rel[i, j] > T or (res["status"] == "ambigua" and rel[i, j] > 0.6 * T)
            if ativo:
                cv2.circle(vis, (int(cx), int(cy)), int(d * 0.75), cores[res["status"]], 2)
    # a grade é confiável? (cobertura geral, nenhuma linha "vazia" => grade deslocada, nenhuma coluna vazia)
    revisar = bool(cob.mean() < 0.80 or cob.mean(axis=1).min() < 0.6 or cob.mean(axis=0).min() < 0.3)
    info = {"angulo": round(ang, 2), "cobertura_grade": round(float(cob.mean()), 2), "revisar_folha": revisar}
    return resultados, vis, info


def corrigir(resultados, gabarito):
    """Compara com o gabarito oficial (lista de 20 letras). Pendentes não entram na nota."""
    acertos = erros = brancos = pendentes = 0
    for res, certa in zip(resultados, gabarito):
        if res["status"] == "ok":
            acertos += res["resposta"] == certa
            erros += res["resposta"] != certa
        elif res["status"] == "branco":
            brancos += 1
        else:
            pendentes += 1
    return {"acertos": int(acertos), "erros": int(erros), "brancos": brancos, "pendentes_revisao": pendentes}


# ----------------------------------------------------------------- identificação do aluno
def ler_codigo_barras(recorte_bgr):
    """Decodifica o código de barras impresso (ex.: 'AL27041158101105'). None se não conseguir."""
    import zxingcpp
    for escala in (1, 2, 3):
        img = recorte_bgr if escala == 1 else cv2.resize(recorte_bgr, None, fx=escala, fy=escala,
                                                         interpolation=cv2.INTER_CUBIC)
        for r in zxingcpp.read_barcodes(img):
            return r.text
    return None
