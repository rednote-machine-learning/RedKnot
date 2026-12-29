"""Forward native accepted tokens to a single HTTP sender; the GPU owner never writes a socket."""
import json
import queue
import threading
import time

_channels = {}
_lock = threading.Lock()


def accepted(uid, token_id, terminal, arrival_ns):
    with _lock:
        channel = _channels.get(uid)
    if channel is not None:
        channel.put(('token', (int(token_id), bool(terminal), arrival_ns)))


class LiveStream:
    def __init__(self, handler, request, model):
        self.handler = handler
        self.uid = request.request_id
        self.codec = handler.server.base_codec.completion_stream(self.uid)
        self.chunks = {'content':'', 'reasoning_content':''}
        self.first_content_ns = None
        self.base = dict(id='chatcmpl-' + self.uid, model=model, object='chat.completion.chunk', created=int(time.time()))
        handler.send_response(200)
        handler.send_header('Content-Type','text/event-stream')
        handler.send_header('Cache-Control','no-cache')
        handler.send_header('Connection','close')
        handler.send_header('x-redknot-capture-id',self.uid)
        handler.end_headers()
        handler.close_connection = True
        self.choice({'role':'assistant'})

    def write(self, data):
        self.handler.wfile.write(b'data: '+json.dumps(data,ensure_ascii=False).encode()+b'\n\n')
        self.handler.wfile.flush()

    def choice(self, delta, finish=None):
        self.write(dict(**self.base, choices=[dict(index=0,delta=delta,finish_reason=finish)]))

    def delta(self, delta):
        for key in self.chunks:
            v=delta.get(key)
            if v:
                self.choice({key:v})
                if self.first_content_ns is None:
                    self.first_content_ns = time.time_ns()
                self.chunks[key]+=v

    def submit(self, owner, request, context):
        channel = queue.SimpleQueue()
        with _lock:
            if self.uid in _channels:raise ValueError('Duplicate native stream capture')
            _channels[self.uid]=channel
        def forward():
            try:channel.put(('done',owner.submit(request,context)))
            except BaseException as err:channel.put(('failed',err))
        thread=threading.Thread(target=forward,daemon=True,name='native-submit')
        thread.start()
        pending=[]
        last_emit=0.
        seen=[]
        try:
            while True:
                kind,value=channel.get()
                if kind=='done':
                    if seen!=value['output_ids']:raise RuntimeError('Streamed native sequence differs from completed request')
                    return value
                if kind=='failed':raise value
                tid,finished,_=value
                seen.append(tid)
                if finished:continue
                pending.append(tid)
                now=time.monotonic()
                # Keep terminal parsing on the checkpoint path. Amortize detokenization as the
                # sequence grows; before the first visible token always drain immediately.
                if self.first_content_ns is None or len(pending)>=16 or now-last_emit>=0.06:
                    self.codec.ids.extend(pending[:-1])
                    for delta in self.codec.feed(pending[-1]):self.delta(delta)
                    pending.clear()
                    last_emit=now
        finally:
            with _lock:_channels.pop(self.uid,None)

    def finish(self, response):
        choice=response['choices'][0]
        assistant=choice['message']
        for key,prefix in self.chunks.items():
            value=assistant.get(key,'')
            if not value.startswith(prefix):raise RuntimeError('Early native text disagrees with checkpoint terminal parser')
            self.delta({key:value[len(prefix):]})
        if assistant.get('tool_calls'):
            calls=[dict(call,index=i) for i,call in enumerate(assistant['tool_calls'])]
            self.choice(dict(tool_calls=calls))
            if self.first_content_ns is None:self.first_content_ns=time.time_ns()
        self.choice({},choice['finish_reason'])
        self.write(dict(**self.base,choices=[],usage=response['usage']))
        self.handler.wfile.write(b'data: [DONE]\n\n');self.handler.wfile.flush()

    def error(self, error):
        self.write(dict(error=dict(message=str(error),type=type(error).__name__)))
        self.handler.wfile.write(b'data: [DONE]\n\n');self.handler.wfile.flush()
