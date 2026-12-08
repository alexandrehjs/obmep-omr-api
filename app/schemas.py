from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class QuestaoDetalhe(BaseModel):
    questao: int = Field(..., ge=1, le=20)
    resposta: Optional[Literal["A", "B", "C", "D", "E"]] = None
    status: Literal["ok", "branco", "multipla", "ambigua"]
    preenchimento: Dict[str, float]


class GradeInfo(BaseModel):
    angulo: float
    cobertura_grade: float
    revisar_folha: bool


class NotaResumo(BaseModel):
    acertos: int
    erros: int
    brancos: int
    anuladas: int = 0
    pendentes_revisao: int
    nota_maxima_possivel: int


class FolhaResultado(BaseModel):
    arquivo: str
    codigo_aluno: Optional[str] = None
    respostas_string: Optional[str] = None
    respostas: Optional[List[Optional[str]]] = None
    detalhes: Optional[List[QuestaoDetalhe]] = None
    nota: Optional[NotaResumo] = None
    info: Optional[GradeInfo] = None
    revisar: bool
    motivos_revisao: List[str]
    lgpd_anonimizado: bool
    tempo_ms: float
    imagem_revisao_base64: Optional[str] = None
    imagem_anonimizada_base64: Optional[str] = None


class LoteResultado(BaseModel):
    total_folhas: int
    aprovadas_automaticamente: int
    para_revisao: int
    erros_leitura_arquivo: int
    resultados: List[FolhaResultado]


class GabaritoOficialResponse(BaseModel):
    arquivo: str
    gabarito: str
    detalhes: List[QuestaoDetalhe]
    info: GradeInfo
    imagem_revisao_base64: Optional[str] = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    modelo_carregado: bool
    caminho_modelo: str
    dispositivo: str
    classes: Dict[int, str]