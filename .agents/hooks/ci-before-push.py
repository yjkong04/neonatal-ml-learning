#!/usr/bin/env python3
"""Block agent `git push` unless `.git/ci-passed` matches HEAD.

Supports Claude Code PreToolUse (tool_input.command) and Cursor
beforeShellExecution (top-level command). Fail open on malformed JSON.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys

MAX_DEPTH = 8

SHELLS = {"sh", "bash", "zsh", "dash", "ksh", "mksh", "ash", "fish"}
KEYWORDS = {"if", "then", "else", "elif", "do", "while", "until", "!", "{", "}", "coproc", "time",
            "builtin", "command"}
LOOPS = {"for", "while", "until", "select", "repeat", "function"}
# Commands whose arguments are plain data, so a bare `git` word is not executed.
INERT = {
    "echo", "printf", "grep", "egrep", "fgrep", "rg", "ag", "ack", "cat", "man", "which",
    "whereis", "type", "whatis", "apropos", "tldr", "info", "help", "ls", "brew", "apt",
    "apt-get", "dnf", "yum", "pacman", "pip", "pip3", "sed", "awk", "head", "tail", "less",
    "more", "history", "alias", "hash", "test", "[", "[[", "gh",
}
# Wrappers that may take a whole command line as one argument.
STRING_WRAPPERS = {"watch", "su", "script", "flock", "tmux", "screen", "parallel", "env",
                   "runuser", "trap"}
FEEDERS = {"xargs", "parallel"}

GIT_VALUE_OPTS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env",
                  "--super-prefix", "--attr-source", "--shallow-file"}
GIT_FLAG_OPTS = {"-p", "-P", "--paginate", "--no-pager", "--bare", "--no-replace-objects",
                 "--no-lazy-fetch", "--no-optional-locks", "--no-advice", "--literal-pathspecs",
                 "--glob-pathspecs", "--noglob-pathspecs", "--icase-pathspecs"}
GIT_INFO_OPTS = {"-v", "--version", "-h", "--help", "--html-path", "--man-path", "--info-path",
                 "--exec-path"}
# Config that can change which refs a push sends or what a subcommand means.
RISKY_CONFIG = re.compile(
    r"^(alias\.|include\.|includeif\.|push\.(default|followtags|recursesubmodules)"
    r"|remote\..*\.(push|mirror)|submodule\.recurse|core\.worktree|extensions\.)",
    re.IGNORECASE,
)
# git subcommands that cannot move HEAD or rewrite local refs.
SAFE_BEFORE_PUSH = {
    "status", "log", "diff", "show", "rev-parse", "rev-list", "ls-files", "ls-remote",
    "ls-tree", "describe", "shortlog", "blame", "annotate", "grep", "cat-file", "merge-base",
    "for-each-ref", "show-ref", "name-rev", "check-ignore", "check-attr", "count-objects",
    "var", "version", "help", "whatchanged", "diff-tree", "diff-index", "diff-files",
    "add", "rm", "mv", "restore", "clean", "apply", "push", "lfs", "cherry", "range-diff",
    "show-branch", "verify-commit", "fsck", "gc",
}
BUILTINS = SAFE_BEFORE_PUSH | {
    "commit", "checkout", "switch", "reset", "revert", "merge", "rebase", "cherry-pick",
    "pull", "am", "fetch", "branch", "tag", "stash", "remote", "config", "worktree",
    "update-ref", "symbolic-ref", "init", "clone", "submodule", "bisect", "reflog",
}

PUSH_SAFE_FLAGS = {
    "verbose", "quiet", "dry-run", "porcelain", "force", "force-with-lease",
    "force-if-includes", "thin", "set-upstream", "progress", "verify", "signed", "atomic",
    "ipv4", "ipv6", "delete",
}
PUSH_BULK_FLAGS = {"all", "branches", "mirror", "tags", "follow-tags", "prune"}
PUSH_VALUE_FLAGS = {"repo", "recurse-submodules", "receive-pack", "exec", "push-option"}
PUSH_FLAGS = sorted(PUSH_SAFE_FLAGS | PUSH_BULK_FLAGS | PUSH_VALUE_FLAGS)

CURRENT_BRANCH = re.compile(
    r"^(?:\$\(|`)\s*git\s+(?:branch\s+--show-current|rev-parse\s+--abbrev-ref\s+HEAD"
    r"|symbolic-ref\s+(?:-q\s+|--quiet\s+)?--short\s+HEAD|rev-parse\s+HEAD)\s*(?:\)|`)$"
)
ASSIGNMENT = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)
DYNAMIC = re.compile(r"[$`]")

MSG_STAMP = ("Push blocked: `.git/ci-passed` does not match HEAD. "
             "Run `make ci` successfully, then push HEAD alone.")
MSG_CHAIN = ("Run `git push` as its own command after `make ci`. "
             "Chaining `{}` before a push is blocked so the stamped HEAD is the one pushed.")
MSG_REF = ("Only pushes of current HEAD are allowed. "
           "`{}` may push a ref other than the stamped HEAD.")


class Deny(Exception):
    pass


class ParseError(Exception):
    pass


# ---------------------------------------------------------------- shell parsing


class Cmd:
    def __init__(self, piped=False):
        self.words: list[str] = []
        self.subs: list[list] = []  # parsed command substitutions
        self.stdin: list[str] = []  # heredoc / here-string bodies
        self.piped = piped
        self.after = ""  # separator that ended this command


class Lexer:
    def __init__(self, text: str):
        self.s = text
        self.i = 0
        self.pending: list[tuple[str, bool, bool, Cmd]] = []

    def peek(self, n=0):
        j = self.i + n
        return self.s[j] if j < len(self.s) else ""

    def parse(self, nested=False) -> list:
        """Return a list of Cmd and the markers '(' and ')' for subshells."""
        out: list = []
        cmd = Cmd()
        depth = 0

        def end(sep):
            nonlocal cmd
            if cmd.words or cmd.subs or cmd.stdin:
                cmd.after = sep
                out.append(cmd)
            cmd = Cmd(piped=sep in ("|", "|&"))

        while self.i < len(self.s):
            c = self.s[self.i]
            two = self.s[self.i:self.i + 2]
            if c in " \t\r":
                self.i += 1
            elif two == "\\\n":
                self.i += 2
            elif c == "#":
                j = self.s.find("\n", self.i)
                self.i = len(self.s) if j < 0 else j
            elif c == "\n":
                self.i += 1
                end("\n")
                self.read_heredocs()
            elif two == "&>":
                self.redirect(cmd)
            elif c in ";&|":
                sep = two if two in ("&&", "||", "|&", ";;") else c
                self.i += len(sep)
                end(sep)
            elif c == "(":
                self.i += 1
                end("(")
                out.append("(")
                depth += 1
            elif c == ")":
                self.i += 1
                end(")")
                if depth:
                    depth -= 1
                    out.append(")")
                elif nested:
                    return out
            elif c in "<>":
                if self.peek(1) == "(":
                    self.i += 2
                    cmd.subs.append(self.parse(nested=True))
                    cmd.words.append("$(...)")
                else:
                    self.redirect(cmd)
            else:
                start = self.i
                word = self.word(cmd)
                if word.isdigit() and self.s[start:self.i] == word and self.peek() in ("<", ">"):
                    continue  # file descriptor prefix of a redirection
                cmd.words.append(word)
        if nested:
            raise ParseError("unterminated $(")
        end("")
        return out

    def redirect(self, cmd):
        m = re.compile(r"&>>?|<<<|<<-?|<>|<&|>&|>>|>\||<|>").match(self.s, self.i)
        op = m.group(0)
        self.i = m.end()
        while self.peek() in (" ", "\t"):
            self.i += 1
        start = self.i
        target = self.word(cmd)
        if op in ("<<", "<<-"):
            quoted = any(q in self.s[start:self.i] for q in "'\"\\")
            self.pending.append((target, op == "<<-", quoted, cmd))
        elif op == "<<<":
            cmd.stdin.append(target)

    def read_heredocs(self):
        pending, self.pending = self.pending, []
        for delim, strip, quoted, cmd in pending:
            lines, begin = [], self.i
            while True:
                if self.i >= len(self.s):
                    # No terminator: likely `<<` in arithmetic, so keep parsing as commands.
                    self.i = begin
                    return
                j = self.s.find("\n", self.i)
                j = len(self.s) if j < 0 else j
                line = self.s[self.i:j]
                self.i = min(j + 1, len(self.s))
                if (line.lstrip("\t") if strip else line) == delim:
                    break
                lines.append(line)
            body = "\n".join(lines)
            cmd.stdin.append(body)
            if not quoted:
                sub = Lexer(body)
                while sub.i < len(body):
                    if body[sub.i] == "\\":
                        sub.i += 2
                    elif sub.substitution(cmd) is None:
                        sub.i += 1

    def substitution(self, cmd):
        """Consume a $(...) or `...` at the cursor and return its raw text."""
        start = self.i
        if self.s.startswith("$((", self.i):
            level, j = 0, self.i + 1
            while j < len(self.s):
                level += {"(": 1, ")": -1}.get(self.s[j], 0)
                j += 1
                if level == 0:
                    break
            else:
                raise ParseError("unterminated $((")
            inner = self.s[start + 3:j - 2]
            if "$(" in inner or "`" in inner:
                cmd.subs.append(Lexer(inner).parse())
            self.i = j
            return self.s[start:j]
        if self.s.startswith("$(", self.i):
            self.i += 2
            cmd.subs.append(self.parse(nested=True))
            return self.s[start:self.i]
        if self.peek() == "`":
            j = self.i + 1
            buf = []
            while j < len(self.s) and self.s[j] != "`":
                if self.s[j] == "\\" and j + 1 < len(self.s):
                    j += 1
                buf.append(self.s[j])
                j += 1
            if j >= len(self.s):
                raise ParseError("unterminated backtick")
            self.i = j + 1
            cmd.subs.append(Lexer("".join(buf)).parse())
            return self.s[start:self.i]
        return None

    def word(self, cmd) -> str:
        buf = []
        s = self.s
        while self.i < len(s):
            c = s[self.i]
            if c in " \t\r\n;&|()<>":
                break
            if c == "\\":
                if self.peek(1) != "\n":
                    buf.append(self.peek(1))
                self.i += 2
            elif c == "'":
                j = s.find("'", self.i + 1)
                if j < 0:
                    raise ParseError("unterminated quote")
                buf.append(s[self.i + 1:j])
                self.i = j + 1
            elif c == "$" and self.peek(1) == "'":
                self.i += 2
                while self.peek() != "'":
                    if not self.peek():
                        raise ParseError("unterminated quote")
                    if self.peek() == "\\":
                        self.i += 1
                        buf.append({"n": "\n", "t": "\t"}.get(self.peek(), self.peek()))
                    else:
                        buf.append(self.peek())
                    self.i += 1
                self.i += 1
            elif c == "$" and self.peek(1) == '"':
                self.i += 1
            elif c == '"':
                self.i += 1
                while self.peek() != '"':
                    d = self.peek()
                    if not d:
                        raise ParseError("unterminated quote")
                    if d == "\\":
                        e = self.peek(1)
                        if e in '"\\$`':
                            buf.append(e)
                        elif e != "\n":
                            buf.append(d + e)
                        self.i += 2
                        continue
                    sub = self.substitution(cmd)
                    if sub is None:
                        buf.append(d)
                        self.i += 1
                    else:
                        buf.append(sub)
                self.i += 1
            else:
                sub = self.substitution(cmd)
                if sub is None:
                    buf.append(c)
                    self.i += 1
                else:
                    buf.append(sub)
        return "".join(buf)


# ---------------------------------------------------------------- git helpers


class Repo:
    def __init__(self, cwd, opts=()):
        self.base = ["git", "-C", cwd, *opts]

    def run(self, *args):
        try:
            r = subprocess.run([*self.base, *args], capture_output=True, text=True,
                               errors="replace", timeout=20)
        except (OSError, subprocess.SubprocessError):
            return ""
        return r.stdout.strip() if r.returncode == 0 else ""

    def commit(self, ref):
        return self.run("rev-parse", "--verify", "--quiet", "--end-of-options", ref + "^{commit}")


def expand_path(cwd, path):
    path = os.path.expanduser(os.path.expandvars(path))
    if cwd is None and not os.path.isabs(path):
        return None
    if DYNAMIC.search(path):
        return None
    return os.path.normpath(os.path.join(cwd or "/", path))


def prog(word):
    name = os.path.basename(word)
    return name[:-4] if name.endswith(".exe") else name


def is_git(word):
    name = prog(word)
    return name == "git" or name == "git-push"


def on(value):
    return value.lower() in ("", "true", "yes", "on", "1")


def long_flag(name):
    if name in PUSH_FLAGS:
        return name
    hits = [f for f in PUSH_FLAGS if f.startswith(name)]
    return hits[0] if len(hits) == 1 else None


def harmless(sub, args):
    """True when this git subcommand cannot change what a later push sends."""
    if sub in SAFE_BEFORE_PUSH:
        return True
    flags = [a for a in args if a.startswith("-")]
    pos = [a for a in args if not a.startswith("-")]
    if sub == "fetch":
        return not any(":" in a or a in ("--update-head-ok", "-u") for a in args)
    if sub == "stash":
        return not pos or pos[0] != "branch"
    if sub == "branch":
        listing = {"-a", "-r", "-v", "-vv", "-l", "--list", "--all", "--remotes", "--verbose",
                   "--show-current", "--merged", "--no-merged", "--contains", "--no-color"}
        if any(f.split("=")[0] not in listing for f in flags):
            return False
        return not pos or bool({"-l", "--list", "--merged", "--no-merged", "--contains"} & set(flags))
    if sub == "tag":
        return not args or (bool({"-l", "--list"} & set(flags))
                            and not {"-d", "--delete", "-f", "--force"} & set(flags))
    if sub == "config":
        return bool({"--get", "--get-all", "--get-regexp", "--list", "-l"} & set(flags)) or (
            pos[:1] in (["get"], ["list"]))
    if sub == "remote":
        return not pos or pos[0] in ("show", "get-url", "add", "set-url")
    if sub in ("worktree", "reflog"):
        return (sub == "reflog" and (not pos or pos[0] == "show")) or pos[:1] == ["list"]
    if sub == "symbolic-ref":
        return len(pos) <= 1 and not {"-d", "--delete"} & set(flags)
    return False


# ---------------------------------------------------------------- analysis


class Gate:
    def __init__(self, cwd, script):
        self.cwd = cwd
        self.mentions_push = "push" in script
        self.mutated = None  # first command that may have moved HEAD
        self.pushed = False
        self.looping = False
        self.env: dict[str, str] = {}
        self.fed = False  # arguments arrive from stdin (xargs)

    def mutate(self, what):
        if self.looping and self.pushed:
            raise Deny(MSG_CHAIN.format(what))
        if self.mutated is None:
            self.mutated = what

    def script(self, text, depth):
        if depth > MAX_DEPTH:
            raise Deny("Push check failed: shell nesting is too deep.")
        self.walk(Lexer(text).parse(), depth)

    def isolated(self, fn, *args):
        saved = (self.cwd, dict(self.env))
        fn(*args)
        self.cwd, self.env = saved

    def walk(self, items, depth):
        for it in items:
            if isinstance(it, Cmd) and it.words and (it.words[0] in LOOPS or it.after == "("):
                self.looping = True
        stack, upstream = [], []
        for it in items:
            if it == "(":
                stack.append((self.cwd, dict(self.env)))
                continue
            if it == ")":
                if stack:
                    self.cwd, self.env = stack.pop()
                continue
            if not it.piped:
                upstream = []
            for sub in it.subs:
                self.isolated(self.walk, sub, depth + 1)
            if it.piped or it.after in ("|", "|&", "&"):
                self.isolated(self.command, it, list(it.words), upstream, depth)
            else:
                self.command(it, list(it.words), upstream, depth)
            upstream += it.words + it.stdin

    def command(self, cmd, words, upstream, depth):
        env = {}
        while words:
            m = ASSIGNMENT.match(words[0])
            if m:
                env[m.group(1)] = m.group(2)
            elif words[0] not in KEYWORDS:
                break
            words.pop(0)
        if not words:
            self.env.update(env)
            return
        name, args = prog(words[0]), words[1:]

        if name in ("cd", "pushd", "chdir"):
            pos = [a for a in args if not (a.startswith("-") and a != "-")]
            target = pos[0] if pos else "~"
            self.cwd = None if target == "-" or cmd.after == "||" else expand_path(self.cwd, target)
            return
        if name == "popd":
            self.cwd = None
            return
        if name in ("export", "declare", "typeset", "readonly"):
            for a in args:
                m = ASSIGNMENT.match(a)
                if m:
                    self.env[m.group(1)] = m.group(2)
            return
        if name == "eval":
            self.script(" ".join(a for a in args if a != "--"), depth + 1)
            return
        if name in SHELLS:
            self.shell(cmd, args, upstream, depth)
            return
        if is_git(name):
            self.git(name, args, {**self.env, **env}, depth)
            return
        if name == "gh":
            pos = [a for a in args if not a.startswith("-")]
            if pos[:2] in (["pr", "checkout"], ["repo", "sync"]) or pos[:1] == ["co"]:
                self.mutate("gh " + " ".join(pos[:2]))
            return
        if name in INERT:
            return

        # Any other program may be a wrapper (env, sudo, timeout, xargs, rtk, ...).
        if name in FEEDERS:
            self.fed = True
        for k, a in enumerate(args):
            m = ASSIGNMENT.match(a)
            if m:
                env[m.group(1)] = m.group(2)
                continue
            inner = prog(a)
            if is_git(a) or inner in SHELLS or inner == "eval":
                saved = dict(self.env)
                self.env.update(env)
                self.isolated(self.command, cmd, args[k:], upstream, depth + 1)
                self.env = saved
                return
            if name in STRING_WRAPPERS and re.search(r"\s", a):
                self.isolated(self.script, a, depth + 1)

    def shell(self, cmd, args, upstream, depth):
        k, inline = 0, False
        while k < len(args):
            a = args[k]
            if a in ("--", "-"):
                k += 1
                break
            if a.startswith("--command="):
                self.isolated(self.script, a.split("=", 1)[1], depth + 1)
                return
            if a == "--command":
                inline = True
            elif a in ("-o", "+o", "-O", "+O", "--rcfile", "--init-file"):
                k += 1
            elif a.startswith("--"):
                pass
            elif len(a) > 1 and a[0] in "-+":
                if a[0] == "-" and "c" in a[1:]:
                    inline = True
                if a[-1] in "oO":
                    k += 1
            else:
                break
            k += 1
        rest = args[k:]
        if inline:
            if rest:
                self.isolated(self.script, rest[0], depth + 1)
        elif not rest or "-s" in args[:k]:
            for body in cmd.stdin:
                self.isolated(self.script, body, depth + 1)
            if cmd.piped:
                for body in upstream + [" ".join(upstream)]:
                    if "git" in body:
                        self.isolated(self.script, body.replace("\\n", "\n"), depth + 1)

    def git(self, name, args, env, depth):
        cwd, opts, risky, aliases = self.cwd, [], [], {}
        for key, val in env.items():
            if key == "GIT_DIR":
                opts.append("--git-dir=" + val)
            elif key == "GIT_WORK_TREE":
                opts.append("--work-tree=" + val)
            elif key.startswith("GIT_CONFIG"):
                risky.append(key)
        if name == "git-push":
            args = ["push", *args]
        k = 0
        while k < len(args) and args[k].startswith("-"):
            opt, eq, val = args[k].partition("=")
            if opt in GIT_VALUE_OPTS:
                if not eq:
                    k += 1
                    val = args[k] if k < len(args) else ""
                if opt == "-C":
                    cwd = expand_path(cwd, val) if val else cwd
                elif opt in ("--git-dir", "--work-tree"):
                    opts.append(f"{opt}={val}")
                elif opt in ("-c", "--config-env"):
                    key, _, value = val.partition("=")
                    if opt == "-c" and key.lower().startswith("alias."):
                        aliases[key[6:].lower()] = value
                    elif RISKY_CONFIG.match(key):
                        risky.append(key)
            elif opt in GIT_FLAG_OPTS:
                if opt == "--bare":
                    opts.append(opt)
            elif opt in GIT_INFO_OPTS or opt == "--list-cmds":
                if not (opt == "--exec-path" and eq):
                    return
            elif "push" in args[k:]:
                raise Deny(f"Push blocked: unrecognized git option `{args[k]}`.")
            else:
                return
            k += 1
        if k >= len(args):
            return
        sub, rest = args[k], args[k + 1:]
        if any(DYNAMIC.search(o) for o in opts):
            cwd = None
        repo = Repo(cwd, opts) if cwd is not None else None

        if DYNAMIC.search(sub):
            if self.mentions_push:
                raise Deny(f"Push blocked: cannot tell which git command `{sub}` runs.")
            self.mutate("git " + sub)
            return

        if depth > MAX_DEPTH:
            raise Deny("Push check failed: git alias nesting is too deep.")
        if sub not in BUILTINS:
            alias = aliases.get(sub.lower())
            if alias is None and repo is not None:
                alias = repo.run("config", "--get", "alias." + sub)
            if alias:
                if alias.startswith("!"):
                    saved, self.cwd = self.cwd, cwd
                    self.isolated(self.script, alias[1:] + " " + shlex.join(rest), depth + 1)
                    self.cwd = saved
                else:
                    try:
                        expanded = shlex.split(alias)
                    except ValueError:
                        expanded = []
                    if expanded:
                        self.git("git", args[:k] + expanded + rest, env, depth + 1)
                return

        if sub == "push":
            self.push(repo, rest, risky)
        elif sub in ("send-pack", "http-push") or (sub in ("subtree", "lfs") and "push" in rest):
            raise Deny(MSG_REF.format("git " + sub))
        elif not harmless(sub, rest):
            self.mutate("git " + sub)

    def push(self, repo, args, risky):
        if self.mutated:
            raise Deny(MSG_CHAIN.format(self.mutated))
        if self.fed:
            raise Deny(MSG_REF.format("xargs git push"))
        self.pushed = True
        if repo is None:
            raise Deny("Could not resolve the git repository for this push. "
                       "Run `git push` on its own from the repository.")
        head = repo.commit("HEAD")
        common = repo.run("rev-parse", "--git-common-dir")
        if not head or not common:
            raise Deny("Could not resolve the git repository for this push.")
        # rev-parse prints the common dir relative to the directory git ran in.
        top = common if os.path.isabs(common) else os.path.join(repo.base[2], common)
        try:
            with open(os.path.join(top, "ci-passed"), encoding="utf-8", errors="replace") as fh:
                stamped = fh.read().strip()
        except OSError:
            stamped = ""
        if stamped != head:
            raise Deny(MSG_STAMP)
        if risky:
            raise Deny(MSG_REF.format(risky[0]))

        pos, delete, remote = [], False, None
        k, only_pos = 0, False
        while k < len(args):
            a = args[k]
            k += 1
            if only_pos or not a.startswith("-") or a == "-":
                pos.append(a)
            elif a in ("--", "--end-of-options"):
                only_pos = True
            elif a.startswith("--"):
                opt, eq, val = a[2:].partition("=")
                negated = opt.startswith("no-")
                flag = long_flag(opt[3:] if negated else opt)
                if flag is None:
                    raise Deny(f"Push blocked: unrecognized push option `{a}`.")
                if negated:
                    delete = delete and flag != "delete"
                    continue
                if flag in PUSH_BULK_FLAGS:
                    raise Deny(MSG_REF.format(a))
                if flag in PUSH_VALUE_FLAGS and not eq:
                    val = args[k] if k < len(args) else ""
                    k += 1
                if flag == "delete":
                    delete = True
                elif flag == "repo":
                    remote = val
                elif flag == "recurse-submodules" and val not in ("check", "no"):
                    raise Deny(MSG_REF.format(a))
            else:
                for n, ch in enumerate(a[1:], 1):
                    if ch == "d":
                        delete = True
                    elif ch == "o":
                        if n == len(a) - 1:
                            k += 1
                        break
                    elif ch not in "vqnfuh46":
                        raise Deny(f"Push blocked: unrecognized push option `{a}`.")

        # The first positional argument is always the repository.
        if pos:
            remote = pos[0]
        specs = pos[1:]
        if delete:
            return  # deleting remote refs sends no commits

        config = {}
        for line in repo.run("config", "--get-regexp", r"^(push|remote|submodule)\.").splitlines():
            key, _, val = line.partition(" ")
            config.setdefault(key, []).append(val)
        if any(on(v) for v in config.get("push.followtags", [])):
            raise Deny(MSG_REF.format("push.followTags"))
        if any(v in ("on-demand", "only") for v in config.get("push.recursesubmodules", [])):
            raise Deny(MSG_REF.format("push.recurseSubmodules"))
        scoped = [key for key in config if key.startswith("remote.")
                  and (remote is None or key.rsplit(".", 1)[0] == "remote." + remote)]
        for key in scoped:
            if key.endswith(".mirror") and any(on(v) for v in config[key]):
                raise Deny(MSG_REF.format(key))
        if not specs:
            if "matching" in config.get("push.default", []):
                raise Deny(MSG_REF.format("push.default=matching"))
            specs = [v for key in scoped if key.endswith(".push") for v in config[key]]

        k = 0
        while k < len(specs):
            spec = specs[k]
            k += 1
            if spec == "tag" and k < len(specs):
                spec = "refs/tags/" + specs[k]
                k += 1
            self.check_ref(repo, spec, head)

    def check_ref(self, repo, spec, head):
        body = spec[1:] if spec.startswith("+") else spec
        if CURRENT_BRANCH.match(body):
            return
        cut = body.find(":", body.rfind(")") + 1 if body.startswith("$(") else 0)
        src, dst = (body, None) if cut < 0 else (body[:cut], body[cut + 1:])
        if CURRENT_BRANCH.match(src) or src in ("HEAD", "@"):
            return
        if src == "" and dst:
            return  # deletion
        if not src or "*" in src or DYNAMIC.search(src):
            raise Deny(MSG_REF.format(spec))
        if repo.commit(src) != head:
            raise Deny(MSG_REF.format(spec))
        # git push may prefer a different ref than rev-parse when names collide.
        for full in ("refs/heads/" + src, "refs/tags/" + src):
            other = repo.commit(full)
            if other and other != head:
                raise Deny(MSG_REF.format(spec))


# ---------------------------------------------------------------- hook protocol


def _command_from_payload(payload: dict) -> str:
    tool = payload.get("tool_input")
    cmd = tool.get("command") if isinstance(tool, dict) and "command" in tool else payload.get("command")
    return cmd if isinstance(cmd, str) else ""


def _cwd_from_payload(payload: dict) -> str:
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd:
        return cwd
    roots = payload.get("workspace_roots")
    if isinstance(roots, list) and roots and isinstance(roots[0], str) and roots[0]:
        return roots[0]
    return os.getcwd()


def _deny(message: str) -> int:
    sys.stderr.write(message + "\n")
    sys.stdout.write(json.dumps(
        {"permission": "deny", "user_message": message, "agent_message": message}) + "\n")
    return 2


def _allow() -> int:
    sys.stdout.write(json.dumps({"permission": "allow"}) + "\n")
    return 0


def main() -> int:
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    except ValueError:
        return _allow()
    if not isinstance(payload, dict):
        return _allow()
    command = _command_from_payload(payload)
    if not command:
        return _allow()

    try:
        Gate(_cwd_from_payload(payload), command).script(command, 0)
    except Deny as exc:
        return _deny(str(exc))
    except (ParseError, RecursionError):
        plain = re.sub(r"[\\'\"\n]", "", command)
        if "git" in plain and "push" in plain:
            return _deny("Push blocked: could not parse this command. Run `git push` on its own.")
    return _allow()


if __name__ == "__main__":
    sys.exit(main())
