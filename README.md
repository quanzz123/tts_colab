# tts_prj

Minimal Text-to-Speech (TTS) inference project using `facebook/mms-tts-vie`.

## Sync to Google Colab

From local terminal (replace host/port with your active Pinggy tunnel):

```bash
rsync -avz -e "ssh -p 35815" --exclude '.git' --exclude '__pycache__' --exclude 'outputs' \
  /home/quan/Workspaces/AI-ML/tts_prj root@acira-136-111-110-146.run.pinggy-free.link:/content/
```

## Run on Colab

```bash
cd /content/tts_prj
pip install -q -r requirements.txt
python3 infer.py
```

Custom text / output:

```bash
python3 infer.py --text "Hôm nay trời đẹp quá." --output outputs/demo.wav
```

Download output back to local:

```bash
scp -P 35815 root@acira-136-111-110-146.run.pinggy-free.link:/content/tts_prj/outputs/output.wav ./outputs/
```
