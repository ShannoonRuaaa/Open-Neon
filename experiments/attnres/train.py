"""Train independent full-history residual queries on frozen Gemma traces."""
import argparse
import json
from pathlib import Path

import torch
import compare as c

# Handwritten teacher inputs. Responses need no labels for hidden-state distillation.
TRAIN = """Explain the phases of the Moon.
Why do leaves change color in autumn?
How does an electric motor work?
Calculate 26 times 7.
List the factors of 36.
What is the boiling point of ethanol?
Write a greeting in Italian.
Compare a set with a list in Python.
Convert 5 feet to inches.
Find the perimeter of a square with side 8.
What causes thunder?
Give a synonym for quick.
Sort the words pear, apple and mango.
Write a SQL query to count orders.
How can a cyclist prevent a flat tire?
Describe the water cycle to a child.
What language is spoken in Brazil?
What is an octagon?
What makes bread rise?
Give three examples of mammals.
Explain the difference between mass and weight.
Why do migrating birds fly in formation?
Which is heavier, a kilogram of rocks or two kilograms of paper?
Finish this sequence: 1, 1, 2, 3, 5.
How do I turn a list into a tuple?
What does a router do?
What is the purpose of a library?
Write one line of poetry about fog.
Describe a quiet mountain village.
Give me a polite way to decline an invitation.
How many minutes are in two hours?
Who wrote Hamlet?
Name two primary colors.
Solve x + 7 = 19.
Give a recipe for tomato soup.
Which instrument has black and white keys?
Explain what a compiler does.
Name the currency of Japan.
Write a Python loop that counts down from ten.
What is photosynthesis?
How do I store apples?
What is a prime number?
Translate thank you into German.
Find the largest integer in this list: 24, 41, 12.
How is paper recycled?
Explain the purpose of a compass.
When should I use a dictionary in Python?
What does a thermostat measure?""".splitlines()

VALID = """Why does rubber stretch?
Name a country in Africa.
Write a haiku about rain.
Calculate 81 divided by 3.
Give two examples of reptiles.
What is a database index?
How do I fold a paper airplane?
Explain the seasons.""".splitlines()


FRESH = [
    ("Compute 47 + 86. Digits only.", "133"),
    ("What is 12 squared? Digits only.", "144"),
    ("What is 8 factorial? Digits only, no commas.", "40320"),
    ("What is 15 percent of 240? Digits only.", "36"),
    ("Convert 3 hours and 22 minutes into minutes. Number only.", "202"),
    ("What is 1024 divided by 16? Number only.", "64"),
    ("Write the capital of Canada. City only.", "Ottawa"),
    ("Give the chemical symbol for sodium. Symbol only.", "Na"),
    ("Which planet is closest to the Sun? Name only.", "Mercury"),
    ("Which continent contains Peru? Continent only.", "South America"),
    ("Name the author of Pride and Prejudice. Full name only.", "Jane Austen"),
    ("Who painted the Mona Lisa? Name only.", "Leonardo da Vinci"),
    ("Python: what does print(17 % 5) output? Output only.", "2"),
    ("Python: what does print('stressed'[::-1]) output? Output only.", "desserts"),
    ("Python: what is the value of 2 ** 10? Number only.", "1024"),
    ("Return the binary representation of decimal 23 without a prefix.", "10111"),
    ("How many bytes are in a kibibyte? Digits only.", "1024"),
    ("Return only the HTML tag that closes a paragraph.", "</p>"),
    ("Repeat exactly: silver lantern", "silver lantern"),
    ("Return these words in reverse order: red green yellow", "yellow green red"),
    ("Return the uppercase form of the word zebra. Word only.", "ZEBRA"),
    ("Write the first four letters of the English alphabet in lowercase without spaces.", "abcd"),
    ("What day comes three days after Friday? Day only.", "Monday"),
    ("What is the next term? 2, 3, 5, 7, 11, 13. Number only.", "17"),
]


class Recorder(c.GemmaResiduals):
    def begin(self, strength):
        super().begin(strength)
        self.history = []
        self.targets = []

    def forward(self, name, value):
        before = self.step
        changed = super().forward(name, value)
        if changed:
            raise RuntimeError("teacher must be read-only")
        if not self.history or self.step > before:
            # Include content tokens and generation boundary. Copy out of ggml memory.
            idx = torch.linspace(1, value.size(1)-1, 6).round().long()
            self.history.append(self.state.blocks[-1][0, idx].clone())
            if self.step:
                self.targets.append(value[0, idx].clone())
        return False


def record(prompts):
    xs, ys = [], []
    for prompt in prompts:
        c.predict(c.encode(c.template(prompt)), 0.)
        xs.append(torch.stack(c.adapter.history))
        ys.append(torch.stack(c.adapter.targets))
    return torch.cat(xs, dim=1), torch.cat(ys, dim=1)


def loss(read, x, target):
    out = read(list(x.unsqueeze(1)))[0]
    return ((out - target).square().sum(-1) /
            target.square().sum(-1).clamp_min(1e-12)).mean()


def fit(path):
    assert not set(TRAIN + VALID).intersection(q for q, _ in c.CASES)
    c.adapter = Recorder("full")
    if not c.lib.configure(c.visit):
        raise RuntimeError("context failed")
    x, y = record(TRAIN)
    vx, vy = record(VALID)
    print(json.dumps(dict(train=list(x.shape), validation=list(vx.shape))))
    model = c.GemmaResiduals("full").requires_grad_(False)
    metrics = []
    for i in range(1, 61):
        read = model.reads[i]
        q = read.query.requires_grad_(True)
        opt = torch.optim.Adam([q], lr=0.0004)
        best = q.detach().clone()
        with torch.no_grad():
            initial = score = loss(read, vx[:i+1], vy[i-1]).item()
        best_step = 0
        for step in range(1, 49):
            ids = torch.randint(x.size(1), (12,))
            opt.zero_grad(set_to_none=True)
            objective = loss(read, x[:i+1, ids], y[i-1, ids])
            objective.backward()
            opt.step()
            if step % 8 == 0:
                with torch.no_grad():
                    val = loss(read, vx[:i+1], vy[i-1]).item()
                    if val < score:
                        best, score, best_step = q.clone(), val, step
        with torch.no_grad():
            q.copy_(best)
        metrics.append([i, initial, score, best_step])
        if i % 10 == 0:
            print(json.dumps(dict(layer_read=i, before=initial, after=score)))
    if not torch.isfinite(torch.tensor(metrics)).all():
        raise RuntimeError("nonfinite fit")
    torch.save(model.state_dict(), path / "queries.pt")
    (path / "validation.json").write_text(json.dumps(metrics))
    print(json.dumps(dict(active=sum(m[3] > 0 for m in metrics),
                          before=sum(m[1] for m in metrics)/60,
                          after=sum(m[2] for m in metrics)/60)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(740)
    c.vocab = c.lib.load_model(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
                               b".local/runtime/llama-b13810")
    if c.vocab != 262144:
        raise RuntimeError("unexpected checkpoint")
    try:
        if args.evaluate or args.fresh:
            settings = [("native", None), ("full", 0.)] + [
                ("full", x) for x in (.001, .003, .01, 1.)]
            for trained in (False, True):
                if trained:
                    c.adapter.load_state_dict(torch.load(args.output / "queries.pt", weights_only=True))
                print(json.dumps(dict(trained=trained)))
                c.evaluate(FRESH if args.fresh else c.CASES, settings)
                if args.fresh:
                    question = "In one short sentence, why does ice float on water?"
                    if not trained:
                        c.generate(question, "native", None, False)
                    c.generate(question, "full", .003, False)
        else:
            args.output.mkdir()
            fit(args.output)
    finally:
        c.lib.shutdown_model()
