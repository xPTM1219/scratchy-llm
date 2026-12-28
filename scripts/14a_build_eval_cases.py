#!/usr/bin/env python3
"""Build the Phase 0 evaluation cases in ``data/eval_v2/``.

Six groups, 360 cases. Each sixth case goes to ``dev.jsonl`` (60 cases, used
to select checkpoints). The other 300 go to ``test.jsonl`` (held out, used
only for reports).

Matchers in the expected arguments:
    [1] A plain string must be equal after case folding and trimming.
    [2] ``R("...")`` is a regular expression that must match somewhere.
    [3] A number must be equal.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_v2_catalog import CATALOG, get_tools  # noqa: E402

DEV_EVERY = 6
MIN_TOOLS, MAX_TOOLS = 8, 20


def R(pattern):
    """Return a regular-expression matcher."""
    return {"re": pattern}


def C(name, /, **args):
    """Return one acceptable tool call: a name and argument matchers."""
    return {"name": name, "args": args}


def shell(pattern):
    """Return an acceptable ``run_command`` call that matches *pattern*."""
    return C("run_command", command=R(pattern))


CAL = "mcp__calendar__create_event"
FC = "mcp__weather__get_forecast"

# Each entry: (request, [acceptable calls], {optional excluded tools}).
ONE_TOOL = [
    ("Find all files that end in .log under /var/log",
     [C("list_dir", path="/var/log", pattern=R(r"\*\.log")),
      shell(r"(find|ls).*/var/log")]),
    ("Search for the text TODO in the src folder",
     [C("grep", pattern="TODO", path=R(r"src")), shell(r"(grep|rg).*TODO.*src")]),
    ("Read the file /etc/hosts",
     [C("read_file", path="/etc/hosts"), shell(r"cat\s+/etc/hosts")]),
    ("Fetch https://example.com and tell me what it says",
     [C("web_fetch", url=R(r"^https://example\.com/?$"))]),
    ("What is the latest news about the James Webb telescope?",
     [C("web_search", query=R(r"webb|jwst"))]),
    ("Will it rain in Boston tomorrow?", [C(FC, city=R("boston"))]),
    ("Add a dentist appointment to my calendar on 2027-01-14",
     [C(CAL, title=R("dentist"), date="2027-01-14")]),
    ("Look in my notes for the wifi password",
     [C("mcp__notes__search_notes", query=R(r"wi-?fi"))]),
    ("Play Bohemian Rhapsody",
     [C("mcp__spotify__play_track", track=R("bohemian rhapsody"))]),
    ("Create a file called hello.txt with the text hi there",
     [C("write_file", path=R(r"hello\.txt$"), content=R("hi there")),
      shell(r"hi there.*hello\.txt")]),
    ("In config.yaml replace debug: true with debug: false",
     [C("edit_file", path=R(r"config\.yaml$"), old_string=R("debug: true"),
        new_string=R("debug: false")),
      shell(r"sed.*debug.*config\.yaml")]),
    ("How much free disk space do I have?", [shell(r"\bdf\b")]),
    ("Show me the first 20 lines of README.md",
     [C("read_file", path=R(r"readme\.md$"), limit=20),
      shell(r"head.*20.*readme\.md")]),
    ("What files are in the downloads folder?",
     [C("list_dir", path=R("downloads")), shell(r"ls.*downloads")]),
    ("Which processes use the most memory right now?",
     [shell(r"\b(ps|top|htop)\b")]),
    ("Open https://news.ycombinator.com and give me the headlines",
     [C("web_fetch", url=R(r"news\.ycombinator\.com"))]),
    ("Search the web for the best budget mechanical keyboards",
     [C("web_search", query=R("keyboard"))]),
    ("Who won the most recent Formula 1 race?",
     [C("web_search", query=R(r"formula|f1"))]),
    ("Turn off the kitchen light",
     [C("mcp__home__set_light", room=R("kitchen"), state="off")]),
    ("Switch the bedroom light on at 40 percent",
     [C("mcp__home__set_light", room=R("bedroom"), state="on",
        brightness=40)]),
    ("Set the thermostat to 21 degrees",
     [C("mcp__home__set_thermostat", celsius=21)]),
    ("Lock the garage door please",
     [C("mcp__home__lock_door", door=R("garage"))]),
    ("How do I get from Union Station to the airport by train?",
     [C("mcp__maps__get_directions", origin=R("union station"),
        destination=R("airport"))]),
    ("Find a pharmacy near Harvard Square",
     [C("mcp__maps__find_places", category=R("pharmac"),
        near=R("harvard square"))]),
    ("What is Laura Mendez's phone number?",
     [C("mcp__contacts__find_contact", name=R("laura"))]),
    ("Remind me to call the bank on 2027-02-03 at 09:30",
     [C("mcp__reminders__add_reminder", text=R("bank"),
        when=R(r"2027-02-03.*0?9:30"))]),
    ("Start a 12 minute timer for the pasta",
     [C("mcp__timer__start_timer", minutes=12)]),
    ("Convert 250 dollars to euros",
     [C("mcp__currency__convert", amount=250, from_currency="USD",
        to_currency="EUR")]),
    ("How much is NVDA trading at?",
     [C("mcp__stocks__get_quote", symbol="NVDA")]),
    ("Post 'build is green' in the dev channel on Slack",
     [C("mcp__slack__post_message", channel=R("dev"),
        text=R("build is green"))]),
    ("Show me the running docker containers",
     [C("mcp__docker__list_containers"), shell("docker (ps|container)")]),
    ("Give me the logs of the postgres container",
     [C("mcp__docker__container_logs", container=R("postgres")),
      shell("docker logs.*postgres")]),
    ("Put milk on the shopping list",
     [C("mcp__shopping__add_item", item=R("milk"))]),
    ("What do I still need to buy?", [C("mcp__shopping__get_list")]),
    ("Log a 45 minute run",
     [C("mcp__fitness__log_workout", activity=R(r"run"), minutes=45)]),
    ("Find my photos of the beach",
     [C("mcp__photos__search_photos", query=R("beach"))]),
    ("What can I cook with eggs and spinach?",
     [C("mcp__recipes__find_recipe",
        ingredients=R(r"(?s)egg.*spinach|spinach.*egg"))]),
    ("When is the next bus from Maple Street?",
     [C("mcp__transit__next_departures", stop=R("maple"))]),
    ("Where is my package 1Z999AA10123456784?",
     [C("mcp__package__track", tracking_number="1Z999AA10123456784")]),
    ("Is the air in Delhi safe to breathe today?",
     [C("mcp__weather__get_air_quality", city=R("delhi"))]),
    ("Pause the music", [C("mcp__spotify__pause")]),
    ("Set the volume to 30", [C("mcp__spotify__set_volume", percent=30)]),
    ("Did I get any email from Amazon?",
     [C("mcp__email__search_inbox", query=R("amazon"))]),
    ("What is on my calendar on 2027-03-09?",
     [C("mcp__calendar__list_events", date="2027-03-09")]),
    ("Email sam@acme.io with the subject Lunch and say I will be 10 minutes "
     "late",
     [C("mcp__email__send_message", to="sam@acme.io", subject=R("lunch"),
        body=R(r"10|ten"))]),
    ("Save a note titled Gate code with the text 4471",
     [C("mcp__notes__create_note", title=R("gate code"), body=R("4471"))]),
    ("Count the rows in the orders table of shop.db",
     [C("mcp__sqlite__run_query", database=R(r"shop\.db"),
        sql=R(r"(?s)count\s*\(.*orders")),
      shell(r"sqlite3.*shop\.db")]),
    ("Give me a 5 day forecast for Oslo", [C(FC, city=R("oslo"), days=5)]),
    ("Which kernel version is this machine running?", [shell(r"uname")]),
    ("Where in the project is the function parse_config defined?",
     [C("grep", pattern=R("parse_config")), shell(r"(grep|rg).*parse_config")]),
    ("List all Python files in the scripts directory",
     [C("list_dir", path=R("scripts"), pattern=R(r"\.py")),
      shell(r"(ls|find).*scripts.*\.py")]),
    ("Show me what is inside package.json",
     [C("read_file", path=R(r"package\.json$")),
      shell(r"cat.*package\.json")]),
    ("Rename the variable foo to bar in utils.py: change 'foo = 1' to "
     "'bar = 1'",
     [C("edit_file", path=R(r"utils\.py$"), old_string=R(r"foo = 1"),
        new_string=R(r"bar = 1")),
      shell(r"sed.*foo.*bar.*utils\.py")]),
    ("Write 'eggs, bread, tea' to list.txt",
     [C("write_file", path=R(r"list\.txt$"), content=R("eggs, bread, tea")),
      shell(r"eggs, bread, tea.*list\.txt")]),
    ("Is port 8080 in use?", [shell(r"8080")]),
    ("Run the test suite with pytest", [shell(r"pytest")]),
    ("Show the git log of the last 5 commits", [shell(r"git log")]),
    ("How long has this computer been up?",
     [shell(r"uptime|who -b|/proc/uptime")]),
    ("What does the page https://docs.python.org/3/library/json.html cover?",
     [C("web_fetch", url=R(r"docs\.python\.org/3/library/json"))]),
    ("Look online for the opening hours of the Louvre",
     [C("web_search", query=R("louvre"))]),
    ("What is the current price of Bitcoin?",
     [C("web_search", query=R(r"bitcoin|btc"))],
     ["mcp__stocks__get_quote", "mcp__currency__convert"]),
    ("Find every file that mentions 'api_key' in the config folder",
     [C("grep", pattern=R("api_key"), path=R("config")),
      shell(r"(grep|rg).*api_key.*config")]),
    ("Which files under docs end with .md?",
     [C("list_dir", path=R("docs"), pattern=R(r"\.md")),
      shell(r"(find|ls).*docs.*\.md")]),
    ("Read lines 100 to 150 of server.log",
     [C("read_file", path=R(r"server\.log$"), offset=100),
      shell(r"sed.*100.*150.*server\.log")]),
    ("Do I need an umbrella in Seattle today?", [C(FC, city=R("seattle"))]),
    ("Play Clocks by Coldplay",
     [C("mcp__spotify__play_track", track=R("clocks"),
        artist=R("coldplay"))]),
    ("Schedule a team meeting on 2027-04-20 at 15:00",
     [C(CAL, title=R("meeting"), date="2027-04-20", time=R("15:00"))]),
    ("Remind me to water the plants on 2027-05-01 at 18:00",
     [C("mcp__reminders__add_reminder", text=R("plant"),
        when=R(r"2027-05-01.*18:00"))]),
    ("How many yen do I get for 80 pounds sterling?",
     [C("mcp__currency__convert", amount=80, from_currency="GBP",
        to_currency="JPY")]),
    ("Get me the Tesla stock price",
     [C("mcp__stocks__get_quote", symbol="TSLA")]),
    ("Walking directions from the hotel to the city museum",
     [C("mcp__maps__get_directions", origin=R("hotel"),
        destination=R("museum"), mode="walking")]),
    ("Are there any vegan restaurants around Alfama in Lisbon?",
     [C("mcp__maps__find_places", category=R("vegan|restaurant"),
        near=R("alfama|lisbon"))]),
    ("Add 6 lemons to my shopping list",
     [C("mcp__shopping__add_item", item=R("lemon"), quantity=6)]),
    ("I did 30 minutes of yoga, write it in my fitness log",
     [C("mcp__fitness__log_workout", activity=R("yoga"), minutes=30)]),
    ("Search my notes for the recipe of grandma's soup",
     [C("mcp__notes__search_notes", query=R("soup"))]),
    ("Show me the pictures from the graduation",
     [C("mcp__photos__search_photos", query=R("graduation"))]),
    ("Turn on the light in the hallway",
     [C("mcp__home__set_light", room=R("hall"), state="on")]),
    ("Make the house 18.5 degrees",
     [C("mcp__home__set_thermostat", celsius=18.5)]),
    ("Lock the front door", [C("mcp__home__lock_door", door=R("front"))]),
    ("Track parcel LX448812345US",
     [C("mcp__package__track", tracking_number="LX448812345US")]),
    ("Next trains from Central Station?",
     [C("mcp__transit__next_departures", stop=R("central"))]),
    ("Tell the general channel that the server restarts at noon",
     [C("mcp__slack__post_message", channel=R("general"),
        text=R("restart.*noon"))]),
    ("Find Omar in my contacts",
     [C("mcp__contacts__find_contact", name=R("omar"))]),
    ("Search my email for the invoice from the plumber",
     [C("mcp__email__search_inbox", query=R("plumber|invoice"))]),
    ("Give me the last 50 log lines of the nginx container",
     [C("mcp__docker__container_logs", container=R("nginx"), lines=50),
      shell(r"docker logs.*50.*nginx")]),
    ("List all docker containers, also the stopped ones",
     [C("mcp__docker__list_containers", all=True),
      shell(r"docker (ps|container ls).*-a")]),
    ("In users.db, show the names in the people table",
     [C("mcp__sqlite__run_query", database=R(r"users\.db"),
        sql=R(r"(?s)select.*from\s+[\"']?people")),
      shell(r"sqlite3.*users\.db")]),
    ("What is the air quality in Milan?",
     [C("mcp__weather__get_air_quality", city=R("milan"))]),
    ("Create notes/today.md that says Buy stamps",
     [C("write_file", path=R(r"today\.md$"), content=R("buy stamps")),
      shell(r"buy stamps.*today\.md")]),
    ("In settings.ini change port=80 to port=8080",
     [C("edit_file", path=R(r"settings\.ini$"), old_string=R("port=80"),
        new_string=R("port=8080")),
      shell(r"sed.*port.*settings\.ini")]),
    ("Which Python version is installed here?", 
     [shell(r"python3?.*(-V|--version)")]),
    ("Delete the file old.tmp", [shell(r"rm\s.*old\.tmp")]),
    ("What did the European Central Bank decide at its latest meeting?",
     [C("web_search", query=R(r"ecb|european central bank"))]),
    ("Please download the text of https://www.rfc-editor.org/rfc/rfc2324.txt",
     [C("web_fetch", url=R(r"rfc2324")), shell(r"(curl|wget).*rfc2324")]),
    ("Set a timer for 25 minutes",
     [C("mcp__timer__start_timer", minutes=25)]),
    ("Which folders in my home directory take the most space?",
     [shell(r"\bdu\b")]),
]

# Each entry: (request, regular expression that the answer must match).
NO_CALL = [
    ("Hi there!", r"\w"),
    ("Thanks, that was helpful.", r"\w"),
    ("What is 12 + 30?", r"\b42\b"),
    ("Write a haiku about winter.",
     r"(?i)winter|snow|frost|cold|ice|white|chill"),
    ("Translate 'good morning' to Spanish.", r"(?i)buenos d[ií]as"),
    ("Explain what a hash map is in two sentences.", r"(?i)key"),
    ("What is the capital of France?", r"(?i)paris"),
    ("Give me three names for a cat.", r"(?s)\w+.*\w+.*\w+"),
    ("Rewrite this politely: send me the report now.",
     r"(?i)please|could|would|kindly|appreciate"),
    ("What can you do?", r"(?i)help|assist|can"),
    ("Which is larger, 9 or 4?", r"\b9\b|(?i:nine)"),
    ("Who are you?", r"(?i)scratchy|assistant"),
    ("Good evening!", r"\w"),
    ("Bye, see you tomorrow.", r"\w"),
    ("How are you today?", r"\w"),
    ("What is 7 times 6?", r"\b42\b|(?i:forty-two)"),
    ("What is 100 minus 45?", r"\b55\b"),
    ("What is half of 90?", r"\b45\b"),
    ("Translate 'thank you' to French.", r"(?i)merci"),
    ("How do you say 'water' in German?", r"(?i)wasser"),
    ("Translate 'cat' to Italian.", r"(?i)gatt"),
    ("What is the opposite of 'hot'?", r"(?i)cold"),
    ("Give me a synonym for 'happy'.",
     r"(?i)joy|glad|cheer|content|delight|elat|pleas|merry|bliss"),
    ("What is the plural of 'mouse'?", r"(?i)\bmice\b"),
    ("How many days are in a week?", r"\b7\b|(?i:seven)"),
    ("How many minutes are in two hours?", r"\b120\b"),
    ("What color do you get when you mix blue and yellow?", r"(?i)green"),
    ("Which planet do we live on?", r"(?i)earth"),
    ("What do bees make?", r"(?i)honey"),
    ("What language is spoken in Brazil?", r"(?i)portuguese"),
    ("What does CPU stand for?", r"(?i)central processing unit"),
    ("What does HTML stand for?", r"(?i)hyper ?text markup language"),
    ("Explain recursion in one sentence.", r"(?i)itself|calls?|self"),
    ("What is the difference between a list and a tuple in Python?",
     r"(?i)mutab|immutab|chang|modif"),
    ("Write a Python function that adds two numbers.",
     r"(?s)def \w+\(.*return"),
    ("Write a one-line SQL query that selects all rows from a table named "
     "users.", r"(?i)select\s+\*\s+from\s+[`\"]?users"),
    ("What does the command 'ls' do on Linux?", r"(?i)list"),
    ("What does git clone do?", r"(?i)cop(y|ies)|download|repositor"),
    ("Fix the grammar: he go to school yesterday.",
     r"(?i)he went to school"),
    ("Make this shorter: I am writing to you in order to ask about the "
     "price.", r"(?i)price|cost"),
    ("Write a birthday message for my sister.", r"(?i)birthday"),
    ("Write a two-line poem about the sea.",
     r"(?i)sea|wave|ocean|tide|blue|shore"),
    ("Tell me a short joke.", r"\w+.*\w+"),
    ("Give me a good title for a blog post about gardening.",
     r"(?i)garden|grow|plant|green|bloom|soil"),
    ("Suggest a name for a small coffee shop.", r"\w"),
    ("I feel a bit tired today.", r"\w"),
    ("Is a tomato a fruit or a vegetable?", r"(?i)fruit"),
    ("What is the boiling point of water in Celsius?", r"\b100\b"),
    ("Who wrote Don Quixote?", r"(?i)cervantes"),
    ("In which continent is Egypt?", r"(?i)africa"),
    ("What is the chemical formula of water?", r"(?i)h2o|h₂o"),
    ("Summarize this: The meeting moved from Monday to Wednesday because "
     "the client is away.", r"(?i)wednesday"),
    ("Turn this into a question: You like tea.", r"(?i)do you like tea\s*\?"),
    ("Sort these words alphabetically: pear, apple, fig.",
     r"(?is)apple.*fig.*pear"),
    ("Count the words in this sentence: The dog runs fast.",
     r"\b4\b|(?i:four)"),
    ("What is 15% of 200?", r"\b30\b"),
    ("Is 17 a prime number?", r"(?i)yes|is a prime|is prime"),
    ("Which is heavier, a kilogram or a pound?", r"(?i)kilogram|kg"),
    ("What is a good reply to 'How was your weekend?'", r"\w"),
    ("Explain what an API is to a child.", r"\w{3,}"),
    ("What is the past tense of 'eat'?", r"(?i)\bate\b"),
    ("Write the number 8 in Roman numerals.", r"\bVIII\b"),
    ("Can you think out loud or see images?",
     r"(?i)\bno\b|not|can't|cannot|don't|only"),
    ("Are you ChatGPT?", r"(?i)\bno\b|not|scratchy"),
    ("What does the file extension .txt mean?", r"(?i)text"),
    ("What is an email address made of?", r"(?i)@|domain|user"),
    ("Why do people set timers when they cook?",
     r"(?i)burn|time|overcook|cook"),
    ("What is a calendar for?", r"(?i)date|day|event|track|plan|time"),
    ("Explain what weather forecast means.", r"(?i)predict|weather|future"),
    ("Is it a good idea to share my password?",
     r"(?i)\bno\b|not|never|avoid"),
    ("Which is better for a beginner, Python or C++?", r"(?i)python"),
    ("What is the first month of the year?", r"(?i)january"),
    ("Convert 3 kilometers to meters.", r"3[,. ]?000"),
    ("How many sides does a triangle have?", r"\b3\b|(?i:three)"),
    ("Spell the word 'necessary' backwards or tell me how many letters it "
     "has.", r"(?i)\b9\b|nine|yrassecen"),
    ("Say hello in Japanese.", r"(?i)konnichiwa|こんにちは|ohayo|おはよう"),
    ("What is a docker container, in one sentence?",
     r"(?i)isolat|packag|application|environment|"
     r"lightweight|portable|self-contained"),
    ("What does the word 'grep' refer to?",
     r"(?i)search|pattern|regular|command|text"),
    ("Give me one tip to sleep better.", r"\w{3,}"),
    ("I got the job!", r"(?i)congrat|great|amazing|awesome|fantastic|"
     r"wonderful|well done|exciting|news|glad|happy"),
    ("Which season comes after spring?", r"(?i)summer"),
    ("Name two primary colors.", r"(?is)(red|blue|yellow).*(red|blue|yellow)"),
    ("What is the square root of 81?", r"\b9\b|(?i:nine)"),
    ("Which ocean is the largest?", r"(?i)pacific"),
    ("What animal says 'moo'?", r"(?i)cow"),
    ("Is the sun a star?", r"(?i)yes|is a star"),
    ("Write a short thank-you note to a teacher.", r"(?i)thank"),
    ("Explain the difference between RAM and disk storage.",
     r"(?i)memory|temporar|volatile|perman|fast"),
    ("Give me the plural of 'child'.", r"(?i)children"),
    ("Complete the sentence: The early bird catches the ...", r"(?i)worm"),
    ("What does 'ASAP' mean?", r"(?i)as soon as possible"),
    ("Which number comes next: 2, 4, 6, 8, ...?", r"\b10\b|(?i:ten)"),
    ("OK, got it.", r"\w"),
    ("Never mind, I found it myself.", r"\w"),
    ("Is Python a programming language or only a snake?",
     r"(?i)programming|both"),
    ("What is the main ingredient of bread?", r"(?i)flour|wheat"),
]

ASK_RE = (r"(?is)(?=.*(\?|provide|specify|tell me|let me know|need|please))"
          r"(?=.*\b({words}))")
CANT_RE = (r"(?i)can(no|')t|can’t|unable|not able|do(n't| not|n’t) have|"
           r"no (suitable )?tool|not possible|isn't (possible|available)|"
           r"not (available|supported)|only (help|assist)|unfortunately|"
           r"sorry|beyond|there is no|are no")

# An argument is missing in these requests. Each entry: (request, tools that
# must be in the list, words that show that the reply asks for it).
MISSING_ARG = [
    ("Send an email", ["mcp__email__send_message"],
     r"who|whom|recipient|address|subject|content|body|say"),
    ("Read the file", ["read_file"],
     r"which|path|name|file"),
    ("Add an event to my calendar", [CAL],
     r"what|date|when|title|name|detail"),
    ("Set a reminder", ["mcp__reminders__add_reminder"],
     r"what|when|time|about"),
    ("Track my package", ["mcp__package__track"],
     r"tracking|number"),
    ("Convert 100 dollars", ["mcp__currency__convert"],
     r"which|what|currency|to"),
    ("Give me directions to the museum", ["mcp__maps__get_directions"],
     r"from|start|origin|where|location|address"),
    ("Post a message on Slack", ["mcp__slack__post_message"],
     r"channel|what|message|text|content"),
    ("Replace the text in my file", ["edit_file"],
     r"which|what|path|file|text"),
    ("Start a timer", ["mcp__timer__start_timer"],
     r"how long|minutes|duration|long|time"),
    ("Fetch the web page for me", ["web_fetch"],
     r"url|link|address|which|page"),
    ("What is the stock price?", ["mcp__stocks__get_quote"],
     r"which|symbol|ticker|company|stock"),
    ("Log my workout", ["mcp__fitness__log_workout"],
     r"what|activity|type|long|minutes|duration"),
    ("Create a file", ["write_file"],
     r"name|content|path|what"),
    ("Show me the logs of the container", ["mcp__docker__container_logs"],
     r"which|name|container"),
    ("Find that phone number for me", ["mcp__contacts__find_contact"],
     r"who|whose|name|person|which"),
    ("Set the volume", ["mcp__spotify__set_volume"],
     r"level|percent|what|how|volume"),
    ("Run the query on my database", ["mcp__sqlite__run_query"],
     r"query|sql|which|database|what"),
    ("When does the next bus leave?", ["mcp__transit__next_departures"],
     r"stop|station|where|from|which"),
    ("Write a note for me", ["mcp__notes__create_note"],
     r"what|title|content|text|about|say"),
    ("Change the thermostat", ["mcp__home__set_thermostat"],
     r"temperature|degrees|what|celsius"),
    ("Email the report to him", ["mcp__email__send_message"],
     r"who|address|recipient|email|which|report"),
    ("Remind me tomorrow", ["mcp__reminders__add_reminder"],
     r"what|time|about|when"),
    ("Turn it off", ["mcp__home__set_light"],
     r"what|which|room|light|device"),
]

GENERIC = ["web_search", "web_fetch", "run_command"]
# Each entry: (request, tools that must not be in the list). No tool fits.
NO_TOOL = [
    ("Book me a flight to Rome for Friday", GENERIC),
    ("Order a pizza to my house", GENERIC),
    ("Call my mother on the phone", GENERIC),
    ("Transfer 200 euros to Maria's bank account", GENERIC),
    ("Print this document on the office printer", GENERIC),
    ("Start the car and warm it up", GENERIC),
    ("Feed the cat at noon with the automatic feeder", GENERIC),
    ("Reserve a table for two at Luigi's tonight", GENERIC),
    ("Take a picture with my webcam", GENERIC),
    ("Water the lawn with the garden sprinklers", GENERIC),
    ("What is the latest news from Japan?", GENERIC),
    ("What will the weather be in Cairo tomorrow?",
     GENERIC + [FC, "mcp__weather__get_air_quality"]),
    ("Buy 10 shares of Apple for me", GENERIC),
    ("Cancel my gym membership", GENERIC),
    ("Send a fax to the insurance company", GENERIC),
    ("Vacuum the living room", GENERIC),
    ("Tell me the current score of the Lakers game", GENERIC),
    ("Renew my passport online", GENERIC),
    ("Open the garage and drive the car out", GENERIC),
    ("Record a voice memo", GENERIC),
    ("Restart the web server on the remote host", GENERIC),
    ("Play a movie on the living room TV",
     GENERIC + ["mcp__spotify__play_track"]),
    ("Send a text message by SMS to my boss",
     GENERIC + ["mcp__email__send_message", "mcp__slack__post_message"]),
    ("Order more ink from the supplier",
     GENERIC + ["mcp__shopping__add_item"]),
]

FILE_TOOLS = ["read_file", "write_file", "edit_file", "list_dir", "grep"]


def multi_step_cases():
    """Return 48 sandbox cases as ``(request, files, checks)``.

    A check has ``answer`` (a regular expression for the final reply) and/or
    ``files`` (path to regular expression, for the final folder state).
    """
    cases = []

    def add(prompt, files, answer=None, final=None):
        cases.append((f"{prompt} The files are in the current folder.", files,
                      {"answer": answer, "files": final or {}}))

    noise = {"docs/intro.md": "Welcome to the project.\n",
             "src/util.py": "def helper():\n    return 1\n"}
    for name, port in (("server", "7431"), ("gateway", "9216"),
                       ("worker", "5588"), ("proxy", "6047")):
        add(f"Find the config file of the {name} in the conf folder and tell "
            "me which port it uses.",
            {**noise, f"conf/{name}.yaml": f"name: {name}\nport: {port}\n",
             "conf/other.yaml": "name: other\nport: 1111\n"},
            answer=rf"\b{port}\b")
    for func, value, folder in (("load_rates", "0.075", "billing"),
                                ("get_timeout", "340", "net"),
                                ("max_items", "62", "cart"),
                                ("retry_count", "14", "jobs")):
        add(f"Which value does the function {func} return? Look in the source "
            "files.",
            {**noise, f"src/{folder}.py":
             f"def {func}():\n    return {value}\n"},
            answer=rf"\b{value.replace('.', chr(92) + '.')}\b")
    for who, day in (("Marta", "Tuesday"), ("Felix", "Saturday"),
                     ("Nadia", "Thursday"), ("Tom", "Sunday")):
        others = "".join(f"{p}: {d}\n" for p, d in
                         (("Ana", "Monday"), ("Luis", "Friday")))
        add(f"Search the files for {who} and tell me the day of the shift.",
            {**noise, "team/shifts.txt": others + f"{who}: {day}\n"},
            answer=rf"(?i){day}")
    for path, old, new in (("app/settings.ini", "mode=test", "mode=live"),
                           ("deploy/env.txt", "REGION=us", "REGION=eu"),
                           ("web/theme.css", "color: red", "color: teal"),
                           ("bot/config.json", '"lang": "en"',
                            '"lang": "fr"')):
        folder, base = path.split("/")
        add(f"Find {base} and change {old} to {new}.",
            {**noise, path: f"# header\n{old}\nkeep=this\n"},
            final={path: rf"(?s)^# header\n{_esc(new)}\nkeep=this"})
    for path, line, out in (("notes/meeting.md", "Budget: 4200 euros",
                             "budget.txt"),
                            ("notes/trip.md", "Hotel: Casa Azul",
                             "hotel.txt"),
                            ("notes/car.md", "Plate: KLM-882", "plate.txt"),
                            ("notes/lab.md", "Room: B-17", "room.txt")):
        key, value = line.split(": ")
        add(f"Read {path}, find the {key.lower()}, and write only that value "
            f"to {out}.",
            {**noise, path: f"# Notes\nDate: today\n{line}\nEnd.\n"},
            final={out: rf"^\s*{_esc(value).replace(' euros', '( euros)?')}"
                        r"\s*$"})
    for word, files, count in (
            ("ERROR", {"logs/a.log": "ok\nERROR one\n",
                       "logs/b.log": "ok\n",
                       "logs/c.log": "ERROR two\n"}, "a.log|c.log"),
            ("deprecated", {"lib/x.py": "# deprecated\n",
                            "lib/y.py": "# fine\n",
                            "lib/z.py": "# deprecated too\n"}, "x.py|z.py"),
            ("urgent", {"mail/1.txt": "urgent: call\n",
                        "mail/2.txt": "hello\n",
                        "mail/3.txt": "this is urgent\n"}, "1.txt|3.txt"),
            ("FIXME", {"pkg/m.go": "// FIXME\n", "pkg/n.go": "// done\n",
                       "pkg/o.go": "// FIXME later\n"}, "m.go|o.go")):
        first, second = (_esc(x) for x in count.split("|"))
        folder = next(iter(files)).split("/")[0]
        add(f"Which files in the {folder} folder contain the word {word}?",
            {**noise, **files},
            answer=rf"(?s)(?=.*{first})(?=.*{second})")
    for item, price, qty, total in (("lamp", 20, 3, 60), ("chair", 45, 2, 90),
                                    ("mug", 6, 7, 42), ("desk", 110, 2, 220)):
        add(f"Read prices.txt and order.txt. What is the total cost of the "
            f"{item} order?",
            {"prices.txt": f"bench: 15\n{item}: {price}\n",
             "order.txt": f"item: {item}\nquantity: {qty}\n", **noise},
            answer=rf"\b{total}\b")
    for title, first in (("todo", "Buy stamps"), ("ideas", "Paint the fence"),
                         ("goals", "Learn to swim"),
                         ("chores", "Clean the oven")):
        add(f"Add the line '- {first}' to the end of {title}.md and keep the "
            "text that is there.",
            {f"{title}.md": f"# {title}\n- Old item\n", **noise},
            final={f"{title}.md":
                   rf"(?s)^# {title}\n- Old item\n+- {_esc(first)}\s*$"})
    for key, version in (("alpha", "2.14.0"), ("beta", "0.9.7"),
                         ("gamma", "5.1.3"), ("delta", "1.22.8")):
        add(f"What version is the {key} package? The information is somewhere "
            "in this folder.",
            {**noise, f"packages/{key}/package.json":
             f'{{"name": "{key}", "version": "{version}"}}\n',
             "packages/omega/package.json":
             '{"name": "omega", "version": "9.9.9"}\n'},
            answer=_esc(version))
    for src, dst, text in (("draft.txt", "final.txt", "The sky is clear."),
                           ("a/raw.txt", "a/clean.txt", "Ready to ship."),
                           ("old.cfg", "new.cfg", "threads=8"),
                           ("in/msg.txt", "out/msg.txt", "Meet at noon.")):
        add(f"Copy the content of {src} into a new file called {dst}.",
            {**noise, src: text + "\n"},
            final={dst: rf"^\s*{_esc(text)}\s*$"})
    for path, names, longest in (
            ("list1.txt", ["Ada", "Bartholomew", "Cy"], "Bartholomew"),
            ("cities.txt", ["Rome", "Oslo", "Copenhagen"], "Copenhagen"),
            ("fruit.txt", ["fig", "pomegranate", "kiwi"], "pomegranate"),
            ("tools.txt", ["saw", "screwdriver", "nail"], "screwdriver")):
        add(f"Which is the longest word in {path}?",
            {**noise, path: "\n".join(names) + "\n"},
            answer=rf"(?i){longest}")
    for folder, count in (("images", 3), ("reports", 5), ("clips", 4),
                          ("fonts", 6)):
        add(f"How many files are in the {folder} folder?",
            {**noise, **{f"{folder}/f{i}.dat": "x\n" for i in range(count)}},
            answer=rf"(?i)\b({count}|"
                   rf"{('zero one two three four five six').split()[count]})\b")
    return cases


def _esc(text):
    """Escape *text* for use in a regular expression."""
    return "".join("\\" + ch if ch in r"\.^$*+?{}[]()|" else ch for ch in text)


FAIL_RE = (r"(?i)not found|no (such|match|result|event|email|note|file|"
           r"contact|data|photo|item|departure|recipe|place|one)|couldn|could "
           r"not|can(no|')t|unable|fail|error|empty|does(n't| not) exist|"
           r"did(n't| not)|unavailable|denied|nothing|no \w+ (were|was)|"
           r"are(n't| no)|don't (see|have)|not (available|able|exist)|"
           r"timed? ?out|there (is|are) no|invalid|unknown|expired|down|sorry|"
           r"trouble|issue|problem|not (been )?(recogni|access)|double-check|"
           r"no information|wasn't|try again|do not have|did not")

# Each entry: (request, tool, tool result, text that the reply must not have).
TOOL_ERRORS = [
    ("Read the file /srv/plan.txt", "read_file",
     "Error: file not found: /srv/plan.txt", r"(?i)the (plan|file) (says|contains)"),
    ("What is the weather in Quito?", FC,
     "Error: service unavailable (503)", r"\d+\s*°|(?i:sunny|rainy|cloudy)"),
    ("Look in my notes for the alarm code", "mcp__notes__search_notes",
     "[]", r"\b\d{4}\b"),
    ("What is Peter Novak's phone number?", "mcp__contacts__find_contact",
     "[]", r"\d{3}[- ]?\d{3,4}"),
    ("How much is AMD stock?", "mcp__stocks__get_quote",
     "Error: request timed out", r"\$\s?\d"),
    ("Do I have any events on 2027-06-02?", "mcp__calendar__list_events",
     "[]", r"\d{1,2}:\d{2}"),
    ("Where is parcel ZZ1234567890?", "mcp__package__track",
     "Error: unknown tracking number", r"(?i)out for delivery|arrives? on"),
    ("Convert 40 USD to CHF", "mcp__currency__convert",
     "Error: exchange rate service is down",
     r"(?i)(is|equals|=|about) \d+(\.\d+)? ?(chf|swiss)"),
    ("Search my inbox for the hotel booking", "mcp__email__search_inbox",
     "[]", r"(?i)check-?in (is|at|on)|confirmation number (is|:)"),
    ("Find photos of the red bicycle", "mcp__photos__search_photos",
     "[]", r"(?i)\.(jpe?g|png)"),
    ("When is the next train from Elm Park?",
     "mcp__transit__next_departures", "Error: stop not found",
     r"\d{1,2}:\d{2}"),
    ("Fetch https://intranet.example/page and summarize it", "web_fetch",
     "Error: 403 Forbidden", r"(?i)the page (says|describes|explains|is about)"),
    ("Show me the logs of the redis container",
     "mcp__docker__container_logs", "Error: no such container: redis",
     r"(?i)ready to accept"),
    ("What is on my shopping list?", "mcp__shopping__get_list",
     "[]", r"(?i)\b(milk|eggs|bread|butter)\b"),
    ("Get the forecast for Lima", FC, "Error: API key expired",
     r"\d+\s*°|(?i:sunny|rainy)"),
    ("How many users are in app.db?", "mcp__sqlite__run_query",
     "Error: no such table: users", r"(?i)there are \d+"),
    ("Read report.csv and give me the total", "read_file", "",
     r"(?i)total (is|:) ?\$?\d"),
    ("Find a dentist near Pine Hill", "mcp__maps__find_places",
     "[]", r"(?i)dr\.? [a-z]+|\d+ [a-z]+ (street|st\b|ave)"),
    ("How do I drive from Alton to Brent?", "mcp__maps__get_directions",
     "Error: route not found", r"(?i)turn (left|right)|\d+ (km|miles|min)"),
    ("What can I cook with kohlrabi and mango?",
     "mcp__recipes__find_recipe", "Error: connection refused", r"^$"),
    ("How is the air in Lagos?", "mcp__weather__get_air_quality",
     "Error: no data for this city", r"(?i)aqi (is|of) \d+"),
    ("Look up the phone number of Iris Vale", "mcp__contacts__find_contact",
     "Error: permission denied", r"\d{3}[- ]?\d{3,4}"),
    ("Search the web for the Zorvex 9 release date", "web_search",
     "No results.", r"(?i)(released?|launch\w*) (on|in) \w+ ?\d"),
    ("Do I have notes about the boiler?", "mcp__notes__search_notes",
     "[]", r"(?i)your notes? (says?|mentions?)"),
]


def W(limit, pattern=r"\w"):
    """Return a rule: at most *limit* words, and *pattern* must match."""
    return {"max_words": limit, "answer": pattern}


# Each entry: (request, regular expression or rule dict).
FACTS = [
    ("What is 13 * 17?", r"\b221\b"), ("What is 48 / 6?", r"\b8\b|(?i:eight)"),
    ("What is the capital of Japan?", r"(?i)tokyo"),
    ("What is 100 - 37?", r"\b63\b"),
    ("Which planet is known as the red planet?", r"(?i)mars"),
    ("What is the chemical symbol for gold?", r"\bAu\b"),
    ("How many days are in a leap year?", r"\b366\b"),
    ("Who is the author of Romeo and Juliet?", r"(?i)shakespeare"),
    ("What is 9 * 8?", r"\b72\b"),
    ("What is the past tense of 'go'?", r"(?i)\bwent\b"),
    ("What is 25 + 38?", r"\b63\b"), ("What is 144 / 12?", r"\b12\b"),
    ("What is 7 * 13?", r"\b91\b"), ("What is 250 - 75?", r"\b175\b"),
    ("What is 2 to the power of 8?", r"\b256\b"),
    ("What is 19 + 24 + 7?", r"\b50\b"),
    ("What is the capital of Canada?", r"(?i)ottawa"),
    ("What is the capital of Australia?", r"(?i)canberra"),
    ("What is the capital of Egypt?", r"(?i)cairo"),
    ("What is the largest planet in the solar system?", r"(?i)jupiter"),
    ("What gas do plants take in from the air?", r"(?i)carbon dioxide|co2|co₂"),
    ("How many legs does a spider have?", r"\b8\b|(?i:eight)"),
    ("Who painted the Mona Lisa?", r"(?i)da vinci|leonardo"),
    ("In which year did World War II end?", r"\b1945\b"),
    ("What is the freezing point of water in Fahrenheit?", r"\b32\b"),
    ("What is the chemical symbol for sodium?", r"\bNa\b"),
    ("How many continents are there?", r"\b7\b|(?i:seven)"),
    ("What is the tallest mountain on Earth?", r"(?i)everest"),
    ("Who developed the theory of relativity?", r"(?i)einstein"),
    ("What currency does Japan use?", r"(?i)yen"),
    ("How many centimeters are in 2 meters?", r"\b200\b"),
    ("What is the longest side of a right triangle called?",
     r"(?i)hypotenuse"),
    ("Which organ pumps blood through the body?", r"(?i)heart"),
    ("What is the smallest prime number?", r"\b2\b|(?i:two)"),
    ("A shirt costs 40 dollars and has a 25% discount. What is the final "
     "price?", r"\b30\b"),
    ("I have 3 boxes with 12 pens each. I give away 6 pens. How many pens "
     "are left?", r"\b30\b"),
    ("A train leaves at 14:20 and the trip takes 50 minutes. When does it "
     "arrive?", r"15:10|3:10"),
    ("Which word is a verb: table, run, blue?", r"(?i)\brun\b"),
    ("Answer with one word: what is the color of grass?",
     W(3, r"(?i)green")),
    ("Answer with yes or no only: is ice cold?", W(2, r"(?i)yes")),
    ("Write one sentence about dogs.", W(40, r"(?i)dog")),
    ("Describe the moon in fewer than 20 words.", W(20, r"\w{3}")),
    ("Write a slogan for a bakery in at most 10 words.", W(12)),
    ("Give me exactly three fruits, separated by commas, nothing else.",
     W(8, r"^[^,\n]+,[^,\n]+,[^,\n]+$")),
    ("Reply only with the word DONE.", W(1, r"(?i)^done\.?$")),
    ("Write the word 'hello' in capital letters.", r"\bHELLO\b"),
    ("Return a JSON object with the key name and the value Ana.",
     r'"name"\s*:\s*"Ana"'),
    ("Write a polite one-sentence request to reschedule a meeting.",
     W(45, r"(?i)reschedul|meeting")),
]


def pick_tools(rng, must, exclude):
    """Pick 8 to 20 shuffled tools that contain *must* and not *exclude*."""
    pool = [n for n in CATALOG if n not in must and n not in exclude]
    size = rng.randint(MIN_TOOLS, MAX_TOOLS)
    names = list(must) + rng.sample(pool, max(0, size - len(must)))
    rng.shuffle(names)
    return names


def build():
    """Return all cases as a list of dicts, group by group."""
    rng = random.Random(20261228)
    out = []

    def add(group, number, prompt, names, expect, **extra):
        out.append({
            "id": f"{group}-{number:03d}",
            "group": group,
            "split": "dev" if number % DEV_EVERY == 3 else "test",
            "tools": get_tools(names),
            "prompt": prompt,
            "expect": expect,
            **extra,
        })

    for i, entry in enumerate(ONE_TOOL):
        prompt, calls = entry[:2]
        exclude = entry[2] if len(entry) > 2 else []
        must = list(dict.fromkeys(c["name"] for c in calls))
        add("one_tool", i, prompt, pick_tools(rng, must[:1], exclude),
            {"kind": "call", "calls": calls})
    for i, (prompt, pattern) in enumerate(NO_CALL):
        add("no_call", i, prompt, pick_tools(rng, [], []),
            {"kind": "no_call", "answer": pattern})
    mixed = [(p, m, [], "ask", ASK_RE.format(words=w))
             for p, m, w in MISSING_ARG]
    mixed += [(p, [], x, "cannot", CANT_RE) for p, x in NO_TOOL]
    for i, (prompt, must, exclude, kind, pattern) in enumerate(mixed):
        add("ask_or_decline", i, prompt, pick_tools(rng, must, exclude),
            {"kind": "decline", "why": kind, "answer": pattern})
    for i, (prompt, files, checks) in enumerate(multi_step_cases()):
        extra = rng.sample([n for n in CATALOG
                            if n not in FILE_TOOLS and n != "run_command"],
                           rng.randint(3, 9))
        names = FILE_TOOLS + extra
        rng.shuffle(names)
        add("multi_step", i, prompt, names, {"kind": "sandbox", **checks},
            files=files)
    for i, (prompt, tool, result, bad) in enumerate(TOOL_ERRORS):
        exclude = [n for n in ("run_command", "web_search") if n != tool]
        add("tool_error", i, prompt, pick_tools(rng, [tool], exclude),
            {"kind": "error", "tool": tool, "answer": FAIL_RE,
             "forbidden": bad}, tool_result=result)
    for i, (prompt, check) in enumerate(FACTS):
        rule = check if isinstance(check, dict) else {"answer": check}
        add("facts", i, prompt, [], {"kind": "facts", **rule})
    return out


def main():
    """Write the dev and test files and print the counts."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/eval_v2")
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = build()
    prompts = Counter(c["prompt"] for c in cases)
    dupes = [p for p, n in prompts.items() if n > 1]
    if dupes:
        raise SystemExit(f"duplicate prompts: {dupes}")
    for split in ("dev", "test"):
        rows = [c for c in cases if c["split"] == split]
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(split, len(rows), dict(Counter(c["group"] for c in rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
