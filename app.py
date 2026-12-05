"""Local web application. Run: python app.py (no Flask/Node needed)."""
import argparse
import json
import math
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
import pandas as pd
from model import ROOT, FEATURES, train_final

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory=str(ROOT/'static'),**kwargs)

    def send_json(self,status,data):
        raw=json.dumps(data,allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(raw)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/api/health':
            self.send_json(200,{'status':'ready','model':'KNN','k':5,'training_rows':891}); return
        if path in ['/download/notebook','/download/train']:
            f=ROOT/('notebook/original_titanic.ipynb' if path.endswith('notebook') else 'data/train.csv')
            raw=f.read_bytes(); self.send_response(200)
            self.send_header('Content-Type','application/octet-stream')
            self.send_header('Content-Disposition',f'attachment; filename="{f.name}"')
            self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw); return
        super().do_GET()

    def do_POST(self):
        if urlsplit(self.path).path != '/api/predict':
            self.send_json(404,{'error':'Unknown endpoint'}); return
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=8192: raise ValueError('Invalid request size.')
            payload=json.loads(self.rfile.read(n))
            if not isinstance(payload,dict): raise ValueError('Expected a passenger record.')
            def number(key,lower,upper,integer=False,optional=False):
                value=payload.get(key)
                if optional and value in ('',None): return float('nan')
                if isinstance(value,bool) or value is None: raise ValueError(f'{key} is required.')
                value=float(value)
                if not math.isfinite(value) or not lower<=value<=upper or (integer and not value.is_integer()):
                    raise ValueError(f'{key} must be between {lower} and {upper}'+(' (whole number).' if integer else '.'))
                return int(value) if integer else value
            pclass=number('Pclass',1,3,True)
            sex=payload.get('Sex')
            embarked=payload.get('Embarked')
            if sex not in ('male','female'): raise ValueError('Select male or female.')
            if embarked not in ('S','C','Q','',None): raise ValueError('Select a valid embarkation port.')
            row=[pclass,sex,number('Age',0,100,optional=True),number('SibSp',0,8,True),number('Parch',0,9,True),number('Fare',0,1000,optional=True),embarked or float('nan')]
            passenger=pd.DataFrame([row],columns=FEATURES)
            model=self.server.model
            prediction=int(model.predict(passenger)[0]); probability=float(model.predict_proba(passenger)[0,1])
            self.send_json(200,{'prediction':prediction,'label':'Survived' if prediction else 'Not Survived','survival_vote_fraction':probability,'survival_votes':round(probability*5),'neighbors':5})
        except (ValueError,TypeError,KeyError,OverflowError) as exc:
            self.send_json(400,{'error':str(exc) or 'Invalid input.'})
        except Exception as exc:
            print('Prediction error:',exc)
            self.send_json(500,{'error':'Prediction failed. Check the terminal.'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()

    model = train_final()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.model = model

    url = f'http://{args.host}:{args.port}'
    print("KNN Model Ready:", url, flush=True)

    if not args.no_browser:
        threading.Timer(.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()


if __name__ == '__main__':
    main()

