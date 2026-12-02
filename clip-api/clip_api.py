"""별소리 CLIP HTTP API. --model-dir는 models/와 text_embeds.json의 상위 폴더."""
import argparse
import base64
import io
import json
import math
import os
import sys
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL = 'CLIP ViT-B/32 ONNX int8'
SKY = 'Night Sky & Horizon'
LABEL = {'Nebula': ('nebula', '성운'), 'Spiral Galaxy': ('galaxy', '나선은하'),
         'Elliptical Galaxy': ('galaxy', '타원은하'), 'Star Cluster': ('star', '성단'),
         SKY: ('artifact', '광해·밤하늘')}
KO = dict(nebula='성운', galaxy='은하', star='별', artifact='오탐')
COMPAT = dict(nebula={'nebula', 'galaxy'}, galaxy={'nebula', 'galaxy'},
              star={'star'}, unknown=set(KO))
LIMIT = 400 * 1024
CLOCK = time.monotonic


class Fault(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code = status, code


def classify(classes: list, probs, kind: str, threshold: float) -> dict:
    scores = dict(zip(classes, map(float, probs)))
    cls = max(scores, key=scores.get)
    label, name = LABEL[cls]
    p, sky = scores[cls], scores[SKY]
    if sky >= threshold:
        keep, reason = False, f'광해·밤하늘로 판정({sky:.2f})'
    elif kind == 'star' and sky >= 0.45:
        keep, reason = False, f'별 후보인데 밤하늘로 판정({sky:.2f})'
    else:
        keep, reason = True, f'{name} 판정({p:.2f})'
    return dict(label=label, label_ko=KO[label], cls=cls, cls_ko=name, p=p,
                p_artifact=sky, keep=keep, reason=reason, probs=scores)


def decode(value: str) -> bytes:
    if not isinstance(value, str):
        raise ValueError('image 문자열 필요')
    if value.startswith('data:'):
        header, sep, value = value.partition(',')
        if not sep or not header.lower().endswith(';base64'):
            raise ValueError('잘못된 data URL')
    if len(value) > 4 * ((LIMIT + 2) // 3):
        raise ValueError('이미지 400KB 초과')
    try:
        raw = base64.b64decode(value, validate=True)
    except ValueError:
        raise ValueError('잘못된 base64') from None
    if not raw or len(raw) > LIMIT:
        raise ValueError('이미지 크기 오류')
    return raw


class Engine:
    def __init__(self, root: Path, threshold: float):
        self.root, self.threshold = root, threshold
        self.lock, self.stats = threading.Lock(), threading.Lock()
        self.slots = threading.BoundedSemaphore(5)  # 실행 1 + 대기 4
        self.start = CLOCK()
        self.session, self.retry, self.error = None, 0., '모델 미로드'
        self.requests = self.last = self.total = 0

    def load(self) -> None:
        with self.lock:
            if self.session is not None or CLOCK() < self.retry:
                return
            try:
                import numpy as np
                import onnxruntime as ort
                from PIL import Image
                self.np, self.image = np, Image
                tables = json.loads((self.root / 'text_embeds.json').read_text('utf-8'))
                parsed = {}
                for version, table in tables.items():
                    names, t = table['classes'], np.asarray(table['T'], dtype=np.float32)
                    if (len(names) != 5 or set(names) != set(LABEL) or t.shape != (5, 512)
                            or not np.isfinite(t).all()):
                        if version == 'v2':
                            raise ValueError('v2 텍스트 클래스 또는 행렬 오류')
                        continue
                    parsed[version] = names, t
                if 'v2' not in parsed:
                    raise ValueError('v2 텍스트 임베딩 없음')
                opt = ort.SessionOptions()
                opt.intra_op_num_threads = 3
                s = ort.InferenceSession(str(self.root / 'models/vision_model_quantized.onnx'),
                                         opt, providers=['CPUExecutionProvider'])
                t0 = CLOCK()
                dummy = s.run(None, {'pixel_values': np.zeros((1, 3, 224, 224), np.float32)})[0]
                if dummy.shape != (1, 512) or not np.isfinite(dummy).all():
                    raise ValueError('모델 출력 오류')
                self.warm = (CLOCK() - t0) * 1000
                self.tables, self.session = parsed, s
            except ImportError:
                self.error = '의존성 로드 실패: 같은 venv에서 python -m pip install numpy Pillow onnxruntime'
            except Exception as e:
                self.error = f'--model-dir의 모델·임베딩 확인: {type(e).__name__}: {str(e)[:240]}'
            self.retry = CLOCK() + 5

    def ready(self) -> None:
        if self.session is None:
            self.load()
        if self.session is None:
            raise Fault(503, 'E_MODEL', self.error)

    def health(self) -> dict:
        self.ready()
        with self.stats:
            return dict(ok=True, service='byeolsori-clip', version='2.0.0', model=MODEL,
                        classes=self.tables['v2'][0], text_embeds='v2', uptime_s=CLOCK()-self.start,
                        requests=self.requests, warmup_ms=self.warm, last_ms=self.last,
                        avg_ms=self.total/max(1, self.requests), threads=3, device='cpu')

    def tensor(self, raw: bytes):
        np, im = self.np, self.image
        with im.open(io.BytesIO(raw)) as src:
            w, h = src.size
            if w*h > 4_194_304 or max(w,h) > 32*min(w,h):
                raise ValueError('이미지 해상도 또는 비율 초과')
            a, b = 224*w//min(w,h), 224*h//min(w,h)
            x, y = round((a-224)/2), round((b-224)/2)
            rgb = src.convert('RGB').resize((a,b), im.Resampling.BICUBIC).crop((x,y,x+224,y+224))
            v = np.asarray(rgb, dtype=np.float32)/255
        v -= np.array([.48145466,.4578275,.40821073], np.float32)
        v /= np.array([.26862954,.26130258,.27577711], np.float32)
        return np.ascontiguousarray(v.transpose(2,0,1)[None])

    def filter(self, body: dict) -> dict:
        t0 = CLOCK()
        if not isinstance(body, dict) or not isinstance(body.get('crops'), list) or len(body['crops']) > 24:
            raise Fault(400, 'E_CROPS', 'crops 배열은 최대 24개')
        threshold, version = body.get('threshold', self.threshold), body.get('text_version', 'v2')
        if type(threshold) not in (int,float) or not 0 <= threshold <= 1 or not isinstance(version,str):
            raise Fault(400, 'E_PARAM', 'threshold 또는 text_version 오류')
        rows, valid = [], []
        for crop in body['crops']:
            c = crop if isinstance(crop, dict) else {}
            row = dict(id=c.get('id'), kind=c.get('kind', 'unknown'))
            rows.append(row)
            try:
                if type(row['id']) not in (str,int) or not isinstance(row['kind'],str) or row['kind'] not in COMPAT:
                    raise ValueError('id 또는 kind 오류')
                valid.append((row, decode(c.get('image'))))
            except ValueError as e:
                row.update(error=str(e), code='E_CROP')
        if rows and not valid:
            raise Fault(400, 'E_CROP', rows[0]['error'])
        self.ready()
        if version not in self.tables:
            raise Fault(400, 'E_VERSION', '지원하지 않는 text_version')
        names, table = self.tables[version]
        with self.lock:
            for row, raw in valid:
                try:
                    x = self.tensor(raw)
                except Exception:
                    row.update(error='이미지를 읽을 수 없음', code='E_IMAGE')
                    continue
                f = self.session.run(None, {'pixel_values': x})[0][0]
                norm = self.np.linalg.norm(f)
                if not math.isfinite(norm) or norm <= 0:
                    raise Fault(503, 'E_INFER', '유효하지 않은 모델 출력')
                logits = 100 * (table @ (f/norm))
                weights = self.np.exp(logits-logits.max())
                row.update(classify(names, weights/weights.sum(), row['kind'], threshold))
        if rows and all('error' in r for r in rows):
            raise Fault(400, 'E_IMAGE', '유효한 이미지 없음')
        ms = (CLOCK()-t0)*1000
        with self.stats:
            self.requests += 1
            self.total += ms
            self.last = ms
        removed = sum(r.get('keep') is False for r in rows)
        return dict(ok=True, model=MODEL, text_embeds=version, ms=ms, count=len(rows), results=rows,
                    kept=len(rows)-removed, removed=removed, threshold=threshold)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(12)

    def log_message(self, *args):
        pass  # 요청 본문·쿼리를 기록하지 않는다.

    def end_headers(self):
        for k,v in [('Access-Control-Allow-Origin','*'), ('Access-Control-Allow-Methods','GET, POST, OPTIONS'),
                    ('Access-Control-Allow-Headers','Content-Type'), ('Access-Control-Max-Age','86400'),
                    ('Cache-Control','no-store')]:
            self.send_header(k,v)
        super().end_headers()

    def reply(self, status: int, data: dict):
        raw = b'' if status == 204 else json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        if raw:
            self.wfile.write(raw)
        route = self.path if self.path in ('/','/filter','/health') else '/?'
        stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        print(f"[clip] {stamp} {status} {self.command} {route} {data.get('count',0)} crops {data.get('ms',0):.0f}ms", file=sys.stderr)

    def dispatch(self):
        eng = self.server.engine
        slot = False
        try:
            if self.command == 'OPTIONS':
                return self.reply(204,{})
            if self.command == 'GET' and self.path == '/':
                out = dict(ok=True,hint='POST /filter, GET /health')
            elif self.command == 'GET' and self.path == '/health':
                out = eng.health()
            elif self.command == 'POST' and self.path == '/filter':
                lengths = self.headers.get_all('Content-Length', [])
                if self.headers.get('Transfer-Encoding') or len(lengths)!=1 or not lengths[0].isascii() or not lengths[0].isdigit():
                    raise Fault(400,'E_LENGTH','Content-Length 필요')
                if len(lengths[0].lstrip('0')) > 8 or int(lengths[0].lstrip('0') or '0') > 8*1024*1024:
                    raise Fault(413,'E_SIZE','요청 8MB 초과')
                slot = eng.slots.acquire(False)
                if not slot:
                    raise Fault(503,'E_BUSY','대기열 가득 참')
                n = int(lengths[0].lstrip('0') or '0')
                raw = self.rfile.read(n)
                try:
                    if len(raw)!=n:
                        raise ValueError()
                    body = json.loads(raw.decode('utf-8'), parse_constant=lambda _: int('invalid'))
                except (ValueError,RecursionError):
                    raise Fault(400,'E_JSON','잘못된 JSON') from None
                out = eng.filter(body)
            else:
                raise Fault(404,'E_ROUTE','없는 경로')
            self.reply(200,out)
        except Fault as e:
            self.reply(e.status, dict(ok=False,error=str(e),code=e.code))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception:
            self.reply(500,dict(ok=False,error='서버 처리 실패',code='E_INTERNAL'))
        finally:
            if slot:
                eng.slots.release()

    do_GET = do_POST = do_OPTIONS = dispatch


def self_test() -> int:
    """실제 루프백 HTTP 요청. 모델·외부 패키지는 필요 없다."""
    import tempfile
    with tempfile.TemporaryDirectory() as d, ThreadingHTTPServer(('127.0.0.1',0), Handler) as server:
        server.engine = Engine(Path(d),.5)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            cases = [('GET','/',None,200),('GET','/health',None,503),('GET','/missing',None,404),
                     ('OPTIONS','/filter',None,204),('POST','/filter','{',400),
                     ('POST','/filter','{"crops":[{"id":1,"image":"!"}]}',400)]
            for method,path,body,status in cases:
                c = HTTPConnection(*server.server_address, timeout=3)
                try:
                    c.request(method,path,body)
                    r = c.getresponse()
                    assert r.status == status and r.getheader('Access-Control-Allow-Origin') == '*'
                    payload = r.read()
                    if status >= 400:
                        assert json.loads(payload)['code'].startswith('E_')
                finally:
                    c.close()
            print('self-test OK')
            return 0
        except Exception as e:
            print(f'self-test 실패: {e!r}',file=sys.stderr)
            return 1
        finally:
            server.shutdown()
            thread.join()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--port',type=int,default=os.getenv('CLIP_PORT','8788'))
    p.add_argument('--model-dir',type=Path,default=os.getenv('CLIP_MODEL_DIR',str(Path.home()/'byeolsori-clip')))
    args = p.parse_args()
    if args.self_test:
        return self_test()
    try:
        drop = float(os.getenv('CLIP_DROP_P','.5'))
        if not 0 <= drop <= 1:
            raise ValueError()
    except ValueError:
        p.error('CLIP_DROP_P는 0~1 사이 숫자')
    with ThreadingHTTPServer(('0.0.0.0',args.port),Handler) as server:
        server.engine = Engine(args.model_dir,drop)
        try:
            server.engine.load()
            if server.engine.session is None:
                print('[clip]',server.engine.error,file=sys.stderr)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
