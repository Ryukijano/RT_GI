# Thread, version 2 (draft, not posted)

Replaces docs/THREAD.md, which describes a superseded result.

## Post 1 (with outputs/light_memory.mp4)

Turn off the sun in a simulated room and a fast renderer can keep showing sunlight that is already gone. We gave the room a separate memory for each light, and the picture is nearly right one frame later.

## Post 2

Physics: light from separate lamps simply adds up.

Graphics: programs that trace bouncing light save time by remembering it, usually as one mixed colour per patch of wall. We keep one memory per lamp, so dimming a lamp is just a multiplication.

## Post 3

Statistics: each traced ray is a random sample, and the memory is a running average. Averages are slow to forget, so old light lingers.

Machine learning: NVIDIA's trained network turns those few noisy rays into a clean picture.

## Post 4

Error against a slow, accurate render of our living room (lower is better, mean of three runs).

One frame after the sun goes:
standard memory 596
no memory 0.065
one per light 0.045

After 64 frames:
0.69, 0.029, 0.027

## Post 5

Robotics: robots can learn in simulated rooms, and outdated light teaches them the wrong thing. But no robot has been trained on this yet.

A test in a kitchen was mixed: when the sun came back, no memory at all did best. Lamps that move are not solved.

## Post 6

No single field gets you here: it took all five. Adding up lamps is itself an old idea.

Credits: living room by Jay-Artist (CC BY 3.0), Spot model from MuJoCo Menagerie, NVIDIA SHaRC (the standard memory) and DLSS Ray Reconstruction (the network).

## Alternative first post A

This simulated room remembers light that is no longer there. Giving each lamp its own memory fixes most of it within one frame.

## Alternative first post B

When you switch off a light, the room goes dark at once. In fast computer graphics, the old glow can hang around for a second or more. Here is a way to clear it in about one frame.

## Where the numbers come from

- Post 4: outputs/seeds.csv, switch 0->1, mean over seeds 1 to 3, columns f1 and f64, rounded. Error is relMSE on the finished 1080p picture.
- Post 5: outputs/kitchen.csv, switch 1->0 (one run): "no cache" has the lowest error at f1, f8, f32 and f64.
- Alternative B, "a second or more": page/index.html.
