# Dataset browser

`python -m app.cli dataset browse` has no login and only listens on your own computer. To share it, run it on a
server with the files in `ops/dataset-browser/`: they put a login in front and run it apart from the rest of nmrkit.

## Set up

```bash
cd ops/dataset-browser
cp .env.example .env && chmod 600 .env    # fill in the address and the storage key
docker run --rm -it caddy:2-alpine caddy hash-password    # once per person
echo 'alice $2a$14$...' >> users          # name and hash, one person per line
docker compose up -d --build
```

Use a storage key that reaches the dataset's bucket only. The browser reads `standardised/`, `metadata/`, `original/`,
`quickcheck/` and `hose/`, and writes `metadata/`, `votes/` and `assignments/`. With a read-only key everything works except saving.

After changing `users`, run `docker compose restart login`.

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
