import serial, time, numpy as np
from scipy.signal import get_window

PORT="COM8"
BAUD=2_000_000
FS=16_000
D=0.06
C=343.0
SYNC=b"\xAA\x55"
FRAME_LEN=8

WIN_MS=64
HOP_MS=32
WIN=int(FS*WIN_MS/1000)
HOP=int(FS*HOP_MS/1000)

INTERP=16
MAX12=D/C
MAX23=D/C
MAX13=2*D/C

ALPHA_NOISE=0.02
K_TRIGGER=3.0      # 先降低一点，保证触发
CONF_TH=2.8
TAU_ERR_US=120.0   # 放宽一点
MAX_THETA=85.0

def u16_to_i16(lo,hi):
    u=lo | (hi<<8)
    return u-65536 if u>=32768 else u

def clamp(x,a,b): return a if x<a else b if x>b else x

def tau_to_theta(tau):
    s=(tau*C)/D
    s=clamp(s,-1,1)
    return float(np.degrees(np.arcsin(s)))

def gcc_phat(sig, ref, fs, max_tau, interp=16):
    n=sig.size+ref.size
    SIG=np.fft.rfft(sig,n=n)
    REF=np.fft.rfft(ref,n=n)
    R=SIG*np.conj(REF)
    R/= (np.abs(R)+1e-12)
    cc=np.fft.irfft(R,n=interp*n)
    max_shift=min(int(interp*fs*max_tau), int(interp*n/2))
    cc=np.concatenate((cc[-max_shift:], cc[:max_shift+1]))
    abscc=np.abs(cc)
    peak=float(np.max(abscc))
    conf=peak/(float(np.mean(abscc))+1e-12)
    shift=int(np.argmax(abscc))-max_shift
    tau=shift/(interp*fs)
    return tau, conf

def main():
    ser=serial.Serial(PORT,BAUD,timeout=0.1)
    ser.reset_input_buffer()
    buf=bytearray()

    x1=np.zeros(0,dtype=np.int16)
    x2=np.zeros(0,dtype=np.int16)
    x3=np.zeros(0,dtype=np.int16)

    w=get_window("hann", WIN, fftbins=True).astype(np.float32)
    noise_rms=1.0
    theta_hold=0.0
    last=time.time()
    frames=0

    try:
        while True:
            buf.extend(ser.read(8192))

            while True:
                idx=buf.find(SYNC)
                if idx<0:
                    if len(buf)>1: buf[:]=buf[-1:]
                    break
                if len(buf)<idx+FRAME_LEN:
                    if idx>0: del buf[:idx]
                    break
                b=buf[idx:idx+FRAME_LEN]
                s1=u16_to_i16(b[2],b[3])
                s2=u16_to_i16(b[4],b[5])
                s3=u16_to_i16(b[6],b[7])
                x1=np.append(x1,np.int16(s1))
                x2=np.append(x2,np.int16(s2))
                x3=np.append(x3,np.int16(s3))
                frames+=1
                del buf[:idx+FRAME_LEN]

            while x1.size>=WIN:
                # 原始窗口统计（不去直流）
                x1w=x1[:WIN]; x2w=x2[:WIN]; x3w=x3[:WIN]
                p2p1=int(x1w.max()-x1w.min())
                p2p2=int(x2w.max()-x2w.min())
                p2p3=int(x3w.max()-x3w.min())

                a1=(x1w.astype(np.float32)-np.mean(x1w))*w
                a2=(x2w.astype(np.float32)-np.mean(x2w))*w
                a3=(x3w.astype(np.float32)-np.mean(x3w))*w

                rms1=float(np.sqrt(np.mean(a1*a1)))
                rms2=float(np.sqrt(np.mean(a2*a2)))
                rms3=float(np.sqrt(np.mean(a3*a3)))
                rms=max(rms1,rms2,rms3)   # 关键：取最大通道触发

                if rms < 1.5*noise_rms:
                    noise_rms=(1-ALPHA_NOISE)*noise_rms + ALPHA_NOISE*max(rms,1.0)

                trig = rms > K_TRIGGER*noise_rms

                tag="no-signal"
                if trig:
                    tau12,c12=gcc_phat(a2,a1,FS,MAX12,interp=INTERP)
                    tau23,c23=gcc_phat(a3,a2,FS,MAX23,interp=INTERP)
                    tau13,c13=gcc_phat(a3,a1,FS,MAX13,interp=INTERP)
                    err_us=abs((tau13-(tau12+tau23))*1e6)

                    ok=(c12>CONF_TH) and (c23>CONF_TH) and (c13>CONF_TH) and (err_us<TAU_ERR_US)
                    if ok:
                        th=0.5*(tau_to_theta(tau12)+tau_to_theta(tau23))
                        theta_hold=clamp(th,-MAX_THETA,MAX_THETA)
                        tag="ok"
                    else:
                        tag="hold"
                else:
                    tau12=tau23=tau13=0.0
                    c12=c23=c13=0.0
                    err_us=0.0

                now=time.time()
                if now-last>=0.2:
                    print(f"{tag:9s} theta={theta_hold:+6.1f}deg | "
                          f"p2p={p2p1}/{p2p2}/{p2p3} | "
                          f"rms1/2/3={rms1:.1f}/{rms2:.1f}/{rms3:.1f} noise={noise_rms:.1f} trig={int(trig)} | "
                          f"c12={c12:.1f} c23={c23:.1f} c13={c13:.1f} err={err_us:.1f}us | frames={frames}")
                    last=now

                x1=x1[HOP:]; x2=x2[HOP:]; x3=x3[HOP:]

    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        ser.close()

if __name__=="__main__":
    main()