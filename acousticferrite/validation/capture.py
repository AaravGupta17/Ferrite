# Open COM5 without pulsing EN/IO0, then pulse EN (RTS) with IO0 high -> normal
# boot; record raw bytes from the ROM banner until "done." or the time limit.
import serial, sys, time
port, out, limit = sys.argv[1], sys.argv[2], float(sys.argv[3])
s = serial.Serial(); s.port = port; s.baudrate = 115200; s.timeout = 0.1
s.dtr = False; s.rts = False; s.open()
f = open(out, 'xb')                               # never overwrite
t0 = time.time()
s.rts = True; time.sleep(0.1); s.rts = False      # EN low->high
buf = b''
while time.time() - t0 < limit:
    chunk = s.read(4096)
    if chunk:
        f.write(chunk); f.flush(); buf += chunk
        if b'\ndone.' in buf: 
            time.sleep(0.5); f.write(s.read(4096)); break
s.close(); f.close()
print(f'captured {len(buf)} bytes in {time.time()-t0:.1f} s; done_seen={b"done." in buf}')
