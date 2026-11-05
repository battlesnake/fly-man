"""Bounded read-only ZIP catalog/README inspection; no full download or code execution."""
import io
import json
from pathlib import Path
import time
import urllib.request
import zipfile


class RemoteZip(io.RawIOBase):
    def __init__(self,url,size):
        self.url,self.size,self.position=url,size,0
        self.bytes_read=0;self.requests=0;self.deadline=time.monotonic()+60
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        if not 0<=position<=self.size:raise ValueError('Out-of-range ZIP seek')
        self.position=position;return position
    def read(self,length=-1):
        length=self.size-self.position if length<0 else min(length,self.size-self.position)
        if not length:return b''
        if self.bytes_read+length>2_000_000 or self.requests>=20 or time.monotonic()>=self.deadline:
            raise RuntimeError('Bounded metadata-only read budget exceeded')
        start=self.position;end=start+length-1
        request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
        with urllib.request.urlopen(request,timeout=min(10,max(1,self.deadline-time.monotonic()))) as response:
            expected=f'bytes {start}-{end}/{self.size}'
            if response.status!=206 or response.headers.get('Content-Range')!=expected:
                raise RuntimeError('Server did not honor the bounded byte range')
            data=response.read(length+1)
        if len(data)!=length:raise RuntimeError('Truncated or oversized range response')
        self.position+=length;self.bytes_read+=length;self.requests+=1
        return data


root=Path('artifacts/research/recovery-datasets-20261101')
metadata=json.loads((root/'zenodo17962789-metadata.json').read_text());item=metadata['files'][0]
remote=RemoteZip(item['links']['self'],item['size'])
with zipfile.ZipFile(remote) as archive:
    entries=[{'name':i.filename,'bytes':i.file_size,'compressed_bytes':i.compress_size} for i in archive.infolist()]
    (root/'archive-catalog.json').write_text(json.dumps(entries,indent=2)+'\n')
    readmes=[]
    for info in archive.infolist():
        if '__MACOSX' in info.filename or not Path(info.filename).name.lower().startswith('readme'):continue
        if info.file_size>500_000:continue
        data=archive.read(info)  # CRC verified by zipfile; no extraction or execution.
        target=root/f'archive-readme-{len(readmes)}.txt';target.write_bytes(data)
        readmes.append({'archive_path':info.filename,'saved_as':str(target),'bytes':len(data)})
report={'archive_url':item['links']['self'],'archive_size':item['size'],'catalog_entries':len(entries),
        'http_requests':remote.requests,'downloaded_bytes':remote.bytes_read,'readmes':readmes,
        'scope':'Read-only central directory and README ranges. Whole-archive published MD5 not verified; no motion arrays extracted and no source code executed.'}
(root/'inspection.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
