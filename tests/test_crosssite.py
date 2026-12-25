import gzip
from harmonifl.share import crosssite_count


def test_overlap_is_per_person_with_suppression(tmp_path):
    source = tmp_path / "site's files"
    source.mkdir()
    for n, expected in [(0, "0"), (1, "<11"), (10, "<11"), (11, "11")]:
        with gzip.open(source / "patient.csv.gz", "wt") as stream:
            stream.write("uniquepid,hospitalid\n,1\n,2\n ,1\n ,2\n01,1\n1,2\n1,2\n1, \n")
            for i in range(n):
                stream.write(f"p{i},1\np{i},2\np{i},3\n")
        assert crosssite_count(source) == expected
