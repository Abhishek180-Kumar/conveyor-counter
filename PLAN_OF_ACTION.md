# Plan of action (draft for the form field "Your plan of action (short)")

Edit the numbers after you run on YOUR real video. Keep it in your own voice.

I built the system with classical computer vision so it runs in real time on a CPU edge box
and does not need training data. First I use four clicked belt corners to turn the off-angle
view into a flat top-down view measured in cm. In that view I measure belt speed with optical
flow on the belt texture (median of many points, objects masked out), and find objects by how
much their colour differs from the belt's current colour, so light changes do not break it.
Touching objects are split using the seams between them. Each object gets an ID and is
tracked with a position prediction from the belt motion, so a lost detection does not lose or
double count it. An object is counted once when its centre crosses a virtual line. Object
speed is the slope of its position over the last 0.6 s. If belt speed stays near zero the
state becomes STOPPED. I tested on [N] real clips: counted [X] vs manual [Y]; belt speed error
about [Z] cm/s against [how you checked]; ~[F] ms per frame on [your laptop]. Known weaknesses:
[write 2-3 real ones you saw].
