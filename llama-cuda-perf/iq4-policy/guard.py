from window import *
def guarded():
    s=modify((12,4,0,2.5,5,4.375,1.0125))
    s=change(s,'adaptive && 4.0f > 0.0f','adaptive')
    s=change(s,'if (count < 2) {','if (count < 3) {')
    s=change(s,'const float ratio = count >= 5 ? 1.0125f : 4.375f*(5 - count);','''// A transfer is exposed at low miss counts. With three or four
        // misses admit only high-reuse candidates. Larger CPU batches
        // can hide an upload without displacing useful work.
        const float ratio = count >= 6 ? 0.75f : count == 5 ? 1.35f : 4.375f*(5 - count);''')
    return s
if __name__=='__main__':
    make('guard',window(guarded()))
