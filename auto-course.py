#!/usr/bin/env python3
"""Scheduled RealTalk source-to-course builder. Only the licensed ICSI speech corpus is accepted."""
import argparse, hashlib, json, math, os, re, shutil, subprocess, sys, tempfile, urllib.request, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
from dataclasses import dataclass

SOURCE = "https://groups.inf.ed.ac.uk/ami/icsi/"
ANNOTATIONS = "https://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_original_transcripts.zip"
AUDIO = "https://groups.inf.ed.ac.uk/ami/ICSIsignals/NXT/{meeting}.interaction.wav"
# The official source's manifest identifies these recordings. No open-ended URL scraping.
MEETINGS = ("Bed002 Bed003 Bed004 Bed005 Bed006 Bed008 Bed009 Bed010 Bed011 Bed012 Bed013 Bed014 Bed015 "
            "Bed016 Bed017 Bdb001 Bmr001 Bmr002 Bmr003 Bmr005 Bmr006 Bmr007 Bmr008 Bmr009 Bmr010 Bmr011 "
            "Bmr012 Bmr013 Bmr014 Bmr015 Bmr016 Bmr018 Bmr019 Bmr020 Bmr021 Bmr022 Bmr023 Bmr024 Bmr025 "
            "Bmr026 Bmr027 Bmr028 Bmr029 Bmr030 Bmr031 Bns001 Bns002 Bns003 Bro003 Bro004 Bro005 Bro007 "
            "Bro008 Bro010 Bro011 Bro012 Bro013 Bro014 Bro015 Bro016 Bro017 Bro018 Bro019 Bro021 Bro022 "
            "Bro023 Bro024 Bro025 Bro026 Bro027 Bro028 Bsr001 Btr001 Btr002 Buw001").split()
LICENSE="https://creativecommons.org/licenses/by/4.0/"
MODEL="Helsinki-NLP/opus-mt-en-zh"
# Use the published model revision with defaults disabled for remote code.
MODEL_REVISION="408d9bc"
WORD=re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
PRIVATE=re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|(?:\+?\d[\s.()\-]*){8,}|\b(?:password|social security number|credit card number)\b",re.I)

@dataclass
class Cue:
    a:int
    b:int
    speaker:str
    en:str

def ident(meeting):
    if meeting not in MEETINGS: raise ValueError("Meeting not on the approved source list")
    return "realtalk-auto-icsi-"+meeting.lower()

def read_catalog(path):
    c=json.loads(Path(path).read_text(encoding="utf-8"))
    if c.get("format")!=1 or not isinstance(c.get("packs"),list): raise ValueError("Invalid existing catalog")
    if len({p["id"] for p in c["packs"]})!=len(c["packs"]): raise ValueError("Duplicate existing course ID")
    if len(c["packs"])>=300: raise ValueError("Catalog at app limit")
    return c

def select(path):
    used={p["id"] for p in read_catalog(path)["packs"]}
    return next((m for m in MEETINGS if ident(m) not in used),"")

def fetch(url,path,max_bytes):
    path=Path(path)
    req=urllib.request.Request(url,headers={"User-Agent":"RealTalkCourseUpdater/1.0 (educational; one meeting per run)"})
    tmp=path.with_suffix(path.suffix+".part")
    try:
        with urllib.request.urlopen(req,timeout=90) as r, tmp.open("wb") as o:
            if not r.geturl().startswith("https://groups.inf.ed.ac.uk/"):
                raise ValueError("Unexpected media host")
            total=0
            while chunk:=r.read(1024*1024):
                total+=len(chunk)
                if total>max_bytes: raise ValueError("Source exceeds size limit")
                o.write(chunk)
        if total<1024: raise ValueError("Unexpectedly small source")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

def transcript(archive,meeting):
    with zipfile.ZipFile(archive) as z:
        names=[n for n in z.namelist() if Path(n).stem.lower()==meeting.lower() and Path(n).suffix.lower() in (".mrt",".xml")]
        if len(names)!=1: raise ValueError(f"Expected one original transcript for {meeting}; found {len(names)}")
        entry=z.getinfo(names[0])
        if entry.file_size>15*1024*1024: raise ValueError("Transcript too large")
        return z.read(entry)

def speech_text(el):
    # Keep the actual orthographic words and emphasis, never read markup as spoken text.
    out=[el.text or ""]
    for child in el:
        tag=child.tag.rsplit("}",1)[-1].lower()
        if tag in {"emphasis","emph","word","w"}: out.append(speech_text(child))
        out.append(child.tail or "")
    return " ".join("".join(out).split())

def parse_mrt(raw):
    root=ET.fromstring(raw)
    segments=[]
    for el in root.iter():
        if el.tag.rsplit("}",1)[-1].lower()!="segment":continue
        a={k.lower():v for k,v in el.attrib.items()}
        speaker=a.get("participant","").strip()
        try:
            start=round(float(a["starttime"])*1000)
            end=round(float(a["endtime"])*1000)
        except (KeyError,ValueError,OverflowError):continue
        en=speech_text(el)
        if not speaker or start<0 or end<=start or not WORD.search(en):continue
        unclear=bool(re.search(r"\b(?:xxx|unintelligible|inaudible)\b|\[|\]|\{\}|(?:^|\s)\w+-\s",en,re.I))
        # Anonymized speaker labels; no names or participant metadata are published.
        if unclear or PRIVATE.search(en): en=""
        segments.append(Cue(start,end,speaker,en))
    if len(segments)<60: raise ValueError("Unexpectedly sparse transcript")
    return sorted(segments,key=lambda s:(s.a,s.b))

# Select naturally moderate original speech; do not change playback tempo.
PACE_MIN=110
PACE_MAX=185
PACE_POLICY="natural-original-110-185-wpm-v1"
def words(c): return len(WORD.findall(c.en))
def pace(c): return 60000*words(c)/(c.b-c.a)
def moderate(c): return PACE_MIN<=pace(c)<=PACE_MAX
def clean_cues(segs):
    # Reject spans with significant overlapping speech or unclear transcript.
    usable=[]
    for i,s in enumerate(segs):
        if not s.en or not 2<=words(s)<=35 or not 250<=s.b-s.a<=16500: continue
        # Nearby overlapping utterances from a different speaker can make matching unreliable.
        overlaps=False
        for j in range(max(0,i-30),min(len(segs),i+30)):
            x=segs[j]
            if x.speaker!=s.speaker and min(x.b,s.b)-max(x.a,s.a)>220 and (not x.en or words(x)>=3):
                overlaps=True;break
        if not overlaps and (words(s)<6 or pace(s)<=210):usable.append(s)
    cues=[]
    i=0
    while i<len(usable):
        s=usable[i]; i+=1
        # Merge nearby short turns only if no third speech segment lies between them.
        while words(s)<10 and i<len(usable):
            n=usable[i];gap=n.a-s.b
            if not -30<=gap<=1100 or n.b-s.a>16000 or words(s)+words(n)>35:break
            if any(v.a>=s.b-30 and v.b<=n.a+30 and v.a<n.a-30 and v.b>s.b+30 for v in segs):
                break
            s=Cue(s.a,n.b,s.speaker if s.speaker==n.speaker else s.speaker+"/"+n.speaker,
                  s.en+(" " if s.en.endswith((".","?","!")) else ". ")+n.en)
            i+=1
        if 10<=words(s)<=35 and moderate(s) and len(re.findall(r"[.!?](?:\s|$)",s.en))<=3:
            if cues and s.a<cues[-1].b: continue
            cues.append(s)
    return cues

def group(cues):
    # Keep chronological, neighboring turns. No lesson mixes multiple conversations.
    groups=[]; batch=[]
    def flush():
        nonlocal batch
        if len(batch)>=20:groups.append(batch)
        batch=[]
    for c in cues:
        if batch and (len(batch)>=28 or c.a-batch[-1].b>35000 or c.b-batch[0].a>480000):
            flush()
        batch.append(c)
    flush()
    # A long recording produces many groups, while each course pack stays bounded.
    return groups[:24]

def select_screened(path):
    # Screen unused recordings by their original annotated speech duration before downloading audio.
    used={p["id"] for p in read_catalog(path)["packs"]}
    candidates=[m for m in MEETINGS if ident(m) not in used]
    if not candidates:return ""
    best=""
    with tempfile.TemporaryDirectory() as t:
        annotation=Path(t)/"original-transcripts.zip"
        fetch(ANNOTATIONS,annotation,25*1024*1024)
        for m in candidates:
            try:
                groups=group(clean_cues(parse_mrt(transcript(annotation,m))))
            except (ValueError,ET.ParseError) as exc:
                print(f"Skipped {m}: {exc}",file=sys.stderr);continue
            print(f"Natural-pace screening: {m}: {len(groups)} eligible groups",file=sys.stderr)
            if len(groups)>=2:return m
            if groups and not best:best=m
    return best

def translate(cues):
    import torch
    from transformers import MarianMTModel,MarianTokenizer
    torch.set_num_threads(min(4,max(1,os.cpu_count() or 2)))
    tokenizer=MarianTokenizer.from_pretrained(MODEL,revision=MODEL_REVISION)
    model=MarianMTModel.from_pretrained(MODEL,revision=MODEL_REVISION,weights_only=True,trust_remote_code=False).eval()
    result=[]
    with torch.inference_mode():
        for i in range(0,len(cues),16):
            texts=[c.en for c in cues[i:i+16]]
            encoded=tokenizer(texts,return_tensors="pt",padding=True,truncation=True,max_length=160)
            generated=model.generate(**encoded,max_new_tokens=100,num_beams=2)
            result.extend(tokenizer.batch_decode(generated,skip_special_tokens=True))
    if len(result)!=len(cues):raise ValueError("Translation count mismatch")
    return result

def valid_translation(t):
    return bool(re.search(r"[\u3400-\u9fff]",t) and len(t)<=500 and not PRIVATE.search(t))

def duration_ms(audio):
    val=subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration",
                                 "-of","default=noprint_wrappers=1:nokey=1",str(audio)],text=True)
    return round(float(val.strip())*1000)

def build(meeting,output,work):
    pid=ident(meeting); work=Path(work);work.mkdir(parents=True,exist_ok=True)
    annotation=work/"original-transcripts.zip"
    fetch(ANNOTATIONS,annotation,25*1024*1024)
    segments=parse_mrt(transcript(annotation,meeting))
    groups=group(clean_cues(segments))
    if not groups:raise ValueError("No group meets 20 medium-length cues; no course published")
    rates=[pace(c) for g in groups for c in g]
    print("Filtered:",len(segments),"segments,",len(groups),"groups,",sum(map(len,groups)),"cues; original estimated WPM range",round(min(rates),1),round(max(rates),1),flush=True)
    source_audio=work/"original.wav"
    fetch(AUDIO.format(meeting=meeting),source_audio,450*1024*1024)
    dur=duration_ms(source_audio)
    if dur<300000 or dur>10000000 or max(c.b for g in groups for c in g)>dur+100:
        raise ValueError("Transcript or source duration inconsistent")
    media_path=work/"meeting.m4a"
    # Denoise and normalize loudness, preserving original timing and voices without synthesis.
    subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-i",str(source_audio),
                    "-map","0:a:0","-vn","-af",
                    "highpass=f=90,lowpass=f=7000,afftdn=nf=-32:tn=1,acompressor=threshold=0.08:ratio=2.5:attack=15:release=150:makeup=1.5,loudnorm=I=-18:TP=-2:LRA=9,aresample=24000",
                    "-c:a","aac","-b:a","96k","-movflags","+faststart",str(media_path)],check=True)
    if abs(duration_ms(media_path)-dur)>1000:raise ValueError("Audio duration changed")
    translations=iter(translate([c for g in groups for c in g]))
    rejected=0
    spk={}; lessons=[]
    def speaker(s):
        return "/".join(spk.setdefault(x,chr(65+len(spk))) for x in s.split("/"))
    rights=f"ICSI Meeting Corpus, ICSI / University of Edinburgh, CC BY 4.0 {LICENSE}。真人会议原声经温和降噪、响度标准化及AAC转码，保持原速和时间标记，按转写词数与原始时长筛选约110–185词/分钟的自然语速片段；采用人工转写时间标记，自动分组和中文机器翻译（可能有误）。非官方教材。"
    source=f"ICSI Meeting Corpus {meeting} — 真实科研/职场会议，口音多样。Janin et al., The ICSI Meeting Corpus, ICASSP 2003."
    for index,g in enumerate(groups,1):
        pairs=[(c,next(translations).strip()) for c in g]
        good=[(c,zh) for c,zh in pairs if valid_translation(zh)]
        rejected+=len(pairs)-len(good)
        if len(good)<20: continue
        cues=[dict(startMs=c.a,endMs=c.b,en=c.en,zh=zh,speaker=speaker(c.speaker)) for c,zh in good]
        lessons.append(dict(id=f"{meeting.lower()}-{index:02}",title=f"自然语速 · 真实会议 {meeting}（{index:02}）",
                            category="职场与会议",source=source,sourceUrl=SOURCE,rights=rights,
                            media="media/meeting.m4a",mediaType="audio",cues=cues))
    print(f"Translation quality gate: {rejected} cues rejected; {len(lessons)} complete groups retained",flush=True)
    if not lessons: raise ValueError("All groups failed translation quality gate; no course published")
    pack=dict(format=1,id=pid,title=f"自然语速 · 真人会议 {meeting}",pacePolicy=PACE_POLICY,lessons=lessons)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        z.writestr("pack.json",json.dumps(pack,ensure_ascii=False,indent=2))
        z.write(media_path,"media/meeting.m4a")
    validate(output,meeting)
    print(f"Built {output.name}: {len(lessons)} groups, {output.stat().st_size} bytes",flush=True)

def validate(path,meeting):
    path=Path(path)
    if not 0<path.stat().st_size<=500*1024*1024:raise ValueError("ZIP size invalid")
    with zipfile.ZipFile(path) as z:
        if set(z.namelist())!={"pack.json","media/meeting.m4a"} or len(z.namelist())!=2 or z.testzip():
            raise ValueError("Invalid course ZIP")
        pack=json.loads(z.read("pack.json"))
        if pack["format"]!=1 or pack["id"]!=ident(meeting): raise ValueError("Wrong course ID")
        lessons=pack["lessons"]; ids=set()
        if not 1<=len(lessons)<=24: raise ValueError("Invalid lesson count")
        with tempfile.TemporaryDirectory() as t:
            audio=Path(t)/"meeting.m4a"
            with z.open("media/meeting.m4a") as f,audio.open("wb") as o:shutil.copyfileobj(f,o)
            dur=duration_ms(audio)
        for lesson in lessons:
            if lesson["id"] in ids or lesson["media"]!="media/meeting.m4a" or LICENSE not in lesson["rights"]:raise ValueError("Bad lesson metadata")
            ids.add(lesson["id"]); prev=-1
            if not 20<=len(lesson["cues"])<=28:raise ValueError("Course group too short/long")
            for c in lesson["cues"]:
                if not (prev<=c["startMs"]<c["endMs"]<=dur+100 and 10<=len(WORD.findall(c["en"]))<=35 and valid_translation(c["zh"]) and not PRIVATE.search(c["en"])):
                    raise ValueError("Invalid cue")
                if pack.get("pacePolicy")==PACE_POLICY and not moderate(Cue(c["startMs"],c["endMs"],"",c["en"])):
                    raise ValueError("Original speech pace out of range")
                prev=c["endMs"]
    return pack

def add_catalog(current,path,meeting,output):
    catalog=read_catalog(current); pack=validate(path,meeting); pid=pack["id"]
    tar=Path(path)
    record=dict(id=pid,title=pack["title"],tag="auto-icsi-"+meeting.lower(),
                asset=tar.name,bytes=tar.stat().st_size,
                sha256=hashlib.file_digest(tar.open("rb"),"sha256").hexdigest(),lessons=len(pack["lessons"]))
    if not re.fullmatch(r"RealTalk-auto-icsi-[a-z0-9]+\.zip",tar.name):raise ValueError("Unexpected filename")
    prior=[p for p in catalog["packs"] if p["id"]==pid]
    if prior and prior[0]!=record:raise ValueError("Conflicting published course; stop")
    if not prior:catalog["packs"].append(record)
    Path(output).write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"Catalog checked: {len(catalog['packs'])} packs, added {record['lessons']} groups")

def self_test():
    raw=("<Meeting>"+"".join(f'<Segment StartTime="{i*7}.0" EndTime="{i*7+6}.0" Participant="speaker{i%2}">This is a simple synthetic test sentence with more than ten words for validation.</Segment>' for i in range(60))+"</Meeting>").encode()
    cues=clean_cues(parse_mrt(raw));g=group(cues)
    assert len(cues)==60 and len(g)==2 and all(20<=len(x)<=28 for x in g)
    assert all(10<=words(c)<=35 and moderate(c) for c in cues)
    assert not moderate(Cue(0,2000,"speaker",cues[0].en))
    assert not moderate(Cue(0,20000,"speaker",cues[0].en))
    with tempfile.TemporaryDirectory() as t:
        f=Path(t)/"catalog.json"; f.write_text('{"format":1,"packs":[]}')
        assert select(f)==MEETINGS[0]
        f.write_text(json.dumps({"format":1,"packs":[{"id":ident(MEETINGS[0])}]}))
        assert select(f)==MEETINGS[1]
    print("Parser, grouping and duplicate prevention tests passed")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    sp=p.add_subparsers(dest="cmd",required=True)
    c=sp.add_parser("select");c.add_argument("catalog")
    c=sp.add_parser("build");c.add_argument("meeting");c.add_argument("output");c.add_argument("work")
    c=sp.add_parser("validate");c.add_argument("meeting");c.add_argument("pack")
    c=sp.add_parser("catalog");c.add_argument("meeting");c.add_argument("pack");c.add_argument("current");c.add_argument("output")
    sp.add_parser("test")
    a=p.parse_args()
    if a.cmd=="select":print(select_screened(a.catalog))
    elif a.cmd=="test":self_test()
    elif a.cmd=="build":build(a.meeting,a.output,a.work)
    elif a.cmd=="validate":print(len(validate(a.pack,a.meeting)["lessons"]))
    else:add_catalog(a.current,a.pack,a.meeting,a.output)
