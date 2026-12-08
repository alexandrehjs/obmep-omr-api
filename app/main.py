from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.schemas import (
    FolhaResultado,
    GabaritoOficialResponse,
    HealthResponse,
    LoteResultado,
)
from app.service import (
    OMRPipelineService,
    decodificar_imagem_segura,
    validar_gabarito,
)

service = OMRPipelineService(model_path=settings.model_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.carregar_modelo()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "API de leitura óptica (OMR) e detecção de regiões (YOLO26n) para cartões-resposta OBMEP, "
        "com decodificação de código de barras, fila de revisão assistida e anonimização LGPD."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["Infraestrutura"])
def health_check():
    return {
        "status": "ok" if service.pronto else "degraded",
        "modelo_carregado": service.pronto,
        "caminho_modelo": service.model_path,
        "dispositivo": service.dispositivo,
        "classes": service.classes,
    }


@app.post("/corrigir", response_model=FolhaResultado, tags=["Correção OMR"])
def corrigir_folha(
    arquivo: UploadFile = File(..., description="Foto ou digitalização do cartão-resposta (JPG/PNG/WEBP)"),
    gabarito: Optional[str] = Form(
        None,
        description="Gabarito oficial de 20 caracteres (ex.: BDBAEBDEACDADCEDCCBC). Use '-' para questão anulada.",
    ),
    conf: float = Form(settings.default_conf, ge=0.05, le=0.95, description="Confiança mínima do detector YOLO"),
    incluir_imagens: bool = Form(True, description="Retornar imagens de revisão e anonimizada (LGPD) em Base64"),
):
    try:
        gabarito_lista = validar_gabarito(gabarito)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    raw_bytes = arquivo.file.read()
    try:
        img_bgr = decodificar_imagem_segura(raw_bytes, max_bytes=settings.max_upload_mb * 1024 * 1024)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return service.processar_imagem(
        img_bgr=img_bgr,
        nome_arquivo=arquivo.filename or "cartao.jpg",
        gabarito=gabarito_lista,
        conf=conf,
        incluir_imagens=incluir_imagens,
    )


@app.post("/extrair-gabarito", response_model=GabaritoOficialResponse, tags=["Correção OMR"])
def extrair_gabarito_oficial(
    arquivo: UploadFile = File(..., description="Imagem do cartão preenchido como GABARITO OFICIAL"),
    conf: float = Form(settings.default_conf, ge=0.05, le=0.95),
):
    """Lê um cartão preenchido pelo professor ('GABARITO OFICIAL') e retorna a string de 20 letras."""
    raw_bytes = arquivo.file.read()
    try:
        img_bgr = decodificar_imagem_segura(raw_bytes, max_bytes=settings.max_upload_mb * 1024 * 1024)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    resultado = service.processar_imagem(
        img_bgr=img_bgr,
        nome_arquivo=arquivo.filename or "gabarito_oficial.jpg",
        gabarito=None,
        conf=conf,
        incluir_imagens=True,
    )

    detalhes = resultado.get("detalhes") or []
    info = resultado.get("info")
    nao_ok = [d for d in detalhes if d["status"] != "ok"]

    if not detalhes or not info or info["revisar_folha"] or nao_ok:
        raise HTTPException(
            status_code=422,
            detail={
                "mensagem": "O cartão oficial possui questões em branco/ambíguas ou grade pouco confiável.",
                "motivos": resultado["motivos_revisao"],
                "questoes_pendentes": nao_ok,
                "imagem_revisao_base64": resultado["imagem_revisao_base64"],
            },
        )

    return {
        "arquivo": resultado["arquivo"],
        "gabarito": resultado["respostas_string"],
        "detalhes": detalhes,
        "info": info,
        "imagem_revisao_base64": resultado["imagem_revisao_base64"],
    }


@app.post("/corrigir-lote", response_model=LoteResultado, tags=["Correção OMR"])
def corrigir_lote(
    arquivos: List[UploadFile] = File(..., description="Lista de fotos/digitalizações de cartões da turma"),
    gabarito: Optional[str] = Form(None, description="Gabarito oficial de 20 caracteres"),
    conf: float = Form(settings.default_conf, ge=0.05, le=0.95),
    incluir_imagens: bool = Form(True),
):
    if not arquivos:
        raise HTTPException(status_code=400, detail="Nenhum arquivo enviado.")
    if len(arquivos) > settings.max_batch_files:
        raise HTTPException(
            status_code=400,
            detail=f"Limite máximo de {settings.max_batch_files} arquivos por lote excedido.",
        )

    try:
        gabarito_lista = validar_gabarito(gabarito)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    resultados: List[dict] = []
    erros_arquivo = 0
    max_bytes = settings.max_upload_mb * 1024 * 1024

    for arq in arquivos:
        nome = arq.filename or "sem_nome.jpg"
        try:
            img_bgr = decodificar_imagem_segura(arq.file.read(), max_bytes=max_bytes)
            res = service.processar_imagem(
                img_bgr=img_bgr,
                nome_arquivo=nome,
                gabarito=gabarito_lista,
                conf=conf,
                incluir_imagens=incluir_imagens,
            )
            resultados.append(res)
        except ValueError as exc:
            erros_arquivo += 1
            resultados.append(
                {
                    "arquivo": nome,
                    "codigo_aluno": None,
                    "respostas_string": None,
                    "respostas": None,
                    "detalhes": None,
                    "nota": None,
                    "info": None,
                    "revisar": True,
                    "motivos_revisao": [f"arquivo inválido: {exc}"],
                    "lgpd_anonimizado": False,
                    "tempo_ms": 0.0,
                    "imagem_revisao_base64": None,
                    "imagem_anonimizada_base64": None,
                }
            )

    para_revisao = sum(1 for r in resultados if r["revisar"])
    aprovadas = len(resultados) - para_revisao

    return {
        "total_folhas": len(resultados),
        "aprovadas_automaticamente": aprovadas,
        "para_revisao": para_revisao,
        "erros_leitura_arquivo": erros_arquivo,
        "resultados": resultados,
    }