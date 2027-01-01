# Dataset browser

`python -m app.cli dataset browse` has no login and only listens on your own computer. To share it, run it on a
server with the files in `ops/dataset-browser/`: they put a login in front and run it apart from the rest of nmrkit.

## Set up

```bash
cd ops/dataset-browser
cp .env.example .env && chmod 600 .env    # fill in the address and the storage key
docker run --rm -it caddy:2-alpine caddy hash-password    # once per person
echo 'alice $2a$14$...' >> users          # name and hash, one person per line
touch people                              # see below; Docker makes a folder of it if it is missing
docker compose up -d --build
```

Use a storage key that reaches the dataset's bucket only. The browser reads `standardised/`, `metadata/`, `original/`,
`quickcheck/` and `hose/`, and writes `metadata/`, `votes/` and `assignments/`. With a read-only key everything works except saving.

After changing `users`, run `docker compose restart login signin`. Whoever has lost or changed their password is signed out then.

## Sign in with ORCID

`signin` shows the sign-in page and keeps people signed in for 14 days, with a cookie. Fill in in `.env`:

- `SESSION_SECRET_KEY`, always: `openssl rand -hex 32`
- `FILES_OWNER`, always: `echo $(id -u):$(id -g)`, for the owner of `users` and `people`
- `ORCID_CLIENT_ID` and `ORCID_CLIENT_SECRET`, from ORCID's Developer Tools. The client needs the redirect address
  `<SITE>/auth/login/orcid/callback`. A client that has one for another site, such as nmrXiv, can take this one too; take the
  client of the production site, as one for ORCID's sandbox does not work with `https://orcid.org`. While these are empty,
  people sign in with name and password only.

Everybody with an ORCID iD can sign in then, see the dataset and upload spectra. They are newcomers: their votes, checks, assignments and
suggestions are saved under their iD, but their verdicts do not count as confirmations, they cannot change metadata, and their
uploads take at most 2 GB each and 10 GB together. Their predictions and structure searches wait for each other, two at a time. The file `people` makes them named persons, or shuts them out:

```text
0000-0002-1825-0097 alice
0000-0001-5109-3700 -
```

Give a person the name that they have in `users`. Otherwise they are two people to the browser, and their saved work stays with the
other name. Run `docker compose restart signin` after a change, and look at
`docker compose logs signin`: with a mistake in the file it does not start, and the log names the line. Restart `login` after a change of `users`.

Scripts can still send name and password with each request.

At its first start the browser downloads the table of shifts from the bucket (over 2 GB unpacked). Predictions wait for it.
The first one also downloads two programs from SourceForge and
GitHub. All are kept in the `cache` volume.

The ¹H shifts come from our own network if its file is at `/cache/nmrkit/shift-model-1H.pt` in that volume, otherwise from CSP5. Copy it there with
`docker compose cp`, no restart is needed. It is neither in this repository nor in the image. Remove the file to go back to CSP5.

## Uploads

People can upload their own spectra and check them. The files stay in the `uploads` volume, visible only to the login that sent
them, for at most 14 days and 20 GB in all. One sample is read at a time, which takes up to 1 GB of memory more.
See [Uploads](/modules/uploads).

Publishing in nmrXiv is off until `NMRXIV_URL` and `NMRXIV_TRANSFER_BUCKET` are set in `.env`. The storage key must be able to
write to and delete from that bucket below `uploads-to-nmrxiv/`. Let the storage delete older files there after a few days,
in case the browser is stopped before it can do so. Try it with a test instance of nmrXiv first: what is published in nmrXiv gets
DOIs and cannot be taken back.

## Address and certificate

The login speaks plain HTTP on port 8770, so put a web server with a certificate in front of it,
and set `ALLOWED_FROM` in `.env` to that server's address. A firewall such as ufw does not cover ports that Docker opens.
For nginx:

```nginx
server {
    listen 443 ssl;
    server_name dataset.example.org;    # the same as SITE in .env
    # ssl_certificate ...

    location / {
        proxy_pass http://SERVER:8770;
        proxy_set_header Host $host;
        proxy_buffering off;            # whole samples are sent as large zip files
        proxy_read_timeout 300s;
        client_max_body_size 2m;        # uploads come in pieces of 2 MB, or of 0.9 MB if they are refused
    }
}
```

## Update

```bash
git pull && NMRKIT_COMMIT=$(git rev-parse --short=12 HEAD) docker compose up -d --build
```

Votes, assignments and metadata are saved under the login name, so give each person their own.
