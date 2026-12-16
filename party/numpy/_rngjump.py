"""How the Mersenne Twister of _rng.py is moved on by 2**128 draws at once (MT19937.jumped).

Its state is 19937 bits that each step turns by the same linear rule, so that any number of steps is a polynomial in one
step. STEPS is the one of 2**128 steps, t**(2**128) modulo the characteristic polynomial of the rule: bit i is the
coefficient of t**i. (Haramoto, Matsumoto, Nishimura, Panneton, L'Ecuyer: Efficient jump ahead for F2-linear random number
generators, 2008.) Worked out by `python -m party.numpy._rngjump`, in a few seconds, which also says whether it is still
the same: the characteristic polynomial comes out of the generator's own bits by the method of Berlekamp and Massey.
"""
import base64

N, M = 624, 397


def _following(words, count):
    """The words of the generator's rule after the first 624, `count` of them."""
    x = list(words)
    for k in range(count):
        y = x[k] & 0x80000000 | x[k + 1] & 0x7FFFFFFF
        x.append(x[k + M] ^ y >> 1 ^ (0x9908B0DF if y & 1 else 0))
    return x


def moved(key, pos):
    """The state (key, pos) after 2**128 steps."""
    steps = int.from_bytes(base64.b85decode(STEPS), "little")
    degree = steps.bit_length() - 1
    start = [key[(pos + i) % N] for i in range(N)]
    words = b"".join(w.to_bytes(4, "little") for w in _following(start, degree))
    total, at = 0, 0
    for digit in reversed(bin(steps)[2:]):          # the states after i steps, for every i that counts, added up
        if digit == "1":
            total ^= int.from_bytes(words[at:at + 4 * N], "little")
        at += 4
    words = total.to_bytes(4 * N, "little")
    first = (pos + degree) % N
    out = [0] * N
    for i in range(N):
        out[(first + i) % N] = int.from_bytes(words[4 * i:4 * i + 4], "little")
    return out, first


def _derive():
    """STEPS as a number."""
    count = 2 * 19937 + 64
    bits = [w & 1 for w in _following(range(1, N + 1), count)[1:]][:count]
    # Berlekamp and Massey. Polynomials are numbers, bit i the coefficient of t**i; `seen` is the sequence so far, the last bit lowest
    c, b, length, since, seen = 1, 1, 0, 1, 0
    for n, bit in enumerate(bits):
        seen = seen << 1 | bit
        if (c & seen).bit_count() & 1:
            kept = c
            c ^= b << since
            if 2 * length <= n:
                length, b, since = n + 1 - length, kept, 1
            else:
                since += 1
        else:
            since += 1
    turned = int(bin(c)[2:].zfill(length + 1)[::-1], 2)      # the characteristic polynomial has them the other way round
    assert length == 19937 and turned.bit_length() == length + 1
    power = 2                                               # t, squared 128 times
    for _ in range(128):
        power = int(bin(power)[2:], 4)                      # the square of a polynomial over two elements: a 0 between its bits
        for at in range(power.bit_length() - 1, length - 1, -1):
            if power >> at & 1:
                power ^= turned << at - length
    return power


STEPS = (
    "V>#Y(#GY`qwwou2<@h70Sw7e%St1_<6}$cCcNbENR_C=y)e<Pbxvj9|s!2!-gNu?r&N*%A(=lPM=<@0bR)kbDdrX1BgM2!Pya&DhXM()}zuZSr=6$B(boKt42~9J&%HGrPSp8vDJ8*>9JAhp8LXVrX"
    "VYlBP)BYURTRvaUcVR(C=|Y5#tIw&9zz$tljrZMPD21CW4%YYZ{5!j{ed9jLS?0-sY1s~k-k@`pQAkqGlsjm5?WN6gy!^aYY?V9o6yA{^0JH?Zfy6kJF_?uNqTp)E)vlMF7(zy#8I@e;hEzNyTt!38"
    "*vz$a)PjP4M9s>`ncpoLMuooCiM5DQr)=`He^nWn>u?1iC_U!`1k6e%$rPb@d;9Q}m+0<7!hp=H=uziqh0HJ$?}rW)mYO?}UQ+ne1=8a_j}@UCiQ7ypeW+?5I+|XaBQlGJ?ZcR)cz2AXX2439RqzNM"
    "LV}>k>44tWKnu^IOwN)h$1x{_u4qAEZSEu8viQ%whjOgnQI|HPoyd#2*+5uIf`z50?b|!`mr1(M9Gw)T!*9mb1u4h!Ijv~UmX1xXwW$;Gmh*_kyB1-cPK{wK(I7;#^I`kz*Di27@}}I&W`VbSl`|;5"
    "YD1y}me9Z;Z>o^t6}U;i!;RNT1Gz<;$i$=y<B;oT@DnTZvFcoZl!C;}+pZpDwy$b!SW~rtGFY{8ns@r~bgy7L{jQRU@(HF-a+EbF@v7%xslk0xhk#ClKWVMJ_B+bSmKPV5N)|z%b!XGJJI^4`duMlC"
    "0b6$TpVr?;6>bgLe<TRk6H)13D3*Dx^7$vm;tc!z&Osy(fHMF~01*~)3wZia8nJR8x2PPq{X(n%&boC}Ig7%Pc<*jC!^uGuZ3uwek#xkC$qvJ{E#y?9-5N5f5;i)PTkZ?P$8}s|BNG(gSdTC`kK-nZ"
    "l9je`*i?6kUf$h2bYZ|-1PM~Dr+~Y@)P%xZGhH3oNT+LzK@JHKDVe)7y#Fjlj!-JZ1%}4&6gnzk*=!CY^!dgnG3&TVk2Sqfq~}R|%aXN6IlB-UTWak*7^MuY%N<6Od8Lfmj+7>qWy{6v8$%lXeaPJl"
    "BtU6htRR?uI92Qa;TmjlFZ<6EhVA$SIq-Mam+LYcU#Y=|?xa15Z1FY1)EH5gx|Dh7;v<mxMMaFerDzg~v_{Y8VK^2|fmSRF4vc8ZUoLPqwMJvOyAk76Hvy({T-+}d6AsZw%iv6-FpLPS{sWbd=%RT|"
    "$8dI&mB6$D;Pv<*z%vC1GLQa&B@7*_ZFi3ZD7yi+M@j&eZsEB2d#_?>LZF{YV)nMM)Jiy1?!Zu^R|;o=!5s!BASf(4nfP_JXO?uiD*TOeI5>r>Ld47fq>?(NK3cEOqR+^^WkQGvo$jAfPx#lQo^WiI"
    "LcD-X)MY}^^XKdJ?J7L7@gqfmLVVP>sS3-dXazTO#R}O59*Pxat;YqJjESSf-mQ>$kT%7CAe+O52!2Av_+-ey?FG6odI4p_ztRdJ>XrMC1E8E>a!+iI#AD`!Vg(UAs2n_XBewvD{3>KfES0PjJ`(ZH"
    "JeP#+xVUxj$;IjnS|tkbd`QjT+TeG740Yv;m&<Vg{wD}lZ#cv#@JT?g);epy-Kr6((FQOsbi1`)`H6%sJ-BbfWPvAyM=LObzUJUz4kjW5R-CmFoDA~hs_fOA+Tv#TBPGY1XBNa#JX3FhUL&JNp8wmR"
    "R;OYNqothcreO!(>1Ptf_A2c@W{8XOAJATDW0rRPPOoK<-~30sSz^lHoH$NG8!T)VUNZx`p`mjs-7~(#SkRE>!fSLz2Q;*le~r@zvrmO!<WabE!YV!62lbuVJ2KOTOeJhxBCNlHGBDk=I|6>PUm7O2"
    "d4c{kzhU!0Sa_an4p0{720Mpk3+~1>=VU1R{M5zd#sL{9gyN2c&7=I~WjcUF_V-ZuK_2w^IaTXr$@9yHbbv3u5@ZFgRk>U|Z;}4k--*JmUdxQpzk%-#@>gL*N;Z&2bs?DEpnh4w8(Eal7e4K=dTwWV"
    "!RwX8_Pv9ma5ao%T(SmgfCY;=j1%h(?FbR&Y6(3~7IfMjD*@iG7XvSHk{AHX_gse~(pJ}k-V~9^M9z^Qv{y&c`A(FIS`?IpEAja4|4NLR=?o0>paJHbSbAl;-BGAEjqK)>IJrjcaHOq<eNdY~xfI7n"
    "sA9+kJ_IPXh@r%Kj5>CWwiw(Bm#15QnKcJ#YrM2w(^*YKB7O)xiB7=jQEx_J=A?>L1=JrEiBnaPVOEe}8CH#6VTC+C9Jt0gY!#6trqnO|EY!3Y`Mk-3&ji;i>}Vx>Kr%oD*=QnNYkLEJdhBc1=MWzw"
    "FlYg~0fkSNA2PS2A;WW+-NFhr;ZUNbg@acnN76XQ%0VRoJcl#Q8Gn$)EXd8!3REjxq|8=U(S3*?xQE%JNdD)8c!Z(`+k#e<_$^;X;Y>-Jy#L7h%{h-*CCDnV8zY(eej!{wqKhp%y8Te)1^`ixGiPdq"
    "lrdL6CaFm7y*ABU$dtoDAeN^P@@Jc&rqVx)23#nL*_RhO3I#Vd2g=`Leq@z$x;uM%0d|hQNd;!=8c`lR8k3>NB@Dy{aL<-EWQG`hIQrSlF#z|ubu1oWHJAQ}uxQQr)?H-pBeMm4IB{K5fAj)eCVDcE"
    "veWEiCF<3yB|~BXK^819lk5B2yr$nAq8Vj|?T1;h@s=_XgzPa4vNb9rkRTJZ#lz5&<8o0`%luynsh}kMjsq-{ZZbwCM_$3qRQ$RdIH>YGFlI=oCE!;OuCxV&jdM2Ib4=_WkPown1o59wfT!+-sC}z$"
    "zWv!iJz42*JPn0B3~XR!F`{^|G>R~Az4=;WzI>W(GVXKj83krzjokqkUzK7G>97qL6Kb}cKFz|@s)+k|NWT4rQk;dN`1pC1LH#d~dun`3iUeLCi7h6Ml_YI&c-Xt^LVs<6@%zn)ip6X`t7J-b{rY{X"
    "0t$`k_tHGJT*$~cf3?MO3M+rPG}?LO_cK0KDkFw`_{dzdZ6?O;{^w`Pi1xP>dzmc<Z`RYZLTZdsxdjjsBDV4kIUm!9)L+gLH`}i5^updrCI3^7T0@@aszE?@aPFfiUcFhfN3fz=1kE}y2Q4bN!j)GR"
    "Gq*~n!Kx3HABLje16~>bW$4z7>|nEAW3ZfKO{d`*C?&yu)*xJW-%U)Ue=TwdGA+rlyhYK2=m#P@<Y3x!DG5EHxf3Xs3qp@`)^cU*%2FB?@1UfBSLE&^00"
)

if __name__ == "__main__":
    print("the same" if _derive() == int.from_bytes(base64.b85decode(STEPS), "little") else "NOT the same")
