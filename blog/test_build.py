import unittest

from build import wire_html


class BlogBuildTests(unittest.TestCase):
    def test_future_post_gets_shared_features(self):
        source = '<html><head><title>Future</title></head><body><main><h1>Future</h1></main></body></html>'
        output = wire_html(source, "future", "css123", "js456")
        self.assertIn('href="../style.css?v=css123"', output)
        self.assertIn('<script defer src="../engagement.js?v=js456"></script>', output)
        self.assertIn('<meta name="blog-post" content="future">', output)
        self.assertIn('<main><h1>Future</h1></main>', output)
        self.assertEqual(output, wire_html(output, "future", "css123", "js456"))

    def test_existing_assets_are_updated_without_duplicates(self):
        source = '''<html><head>
<link rel="stylesheet" href="../style.css">
<script defer src="../engagement.js?v=old"></script>
<meta name="blog-post" content="existing">
<script>const example = "<head>";</script>
</head><body><main><h1>Existing</h1></main></body></html>'''
        output = wire_html(source, "existing", "newcss", "newjs")
        self.assertEqual(output.count("engagement.js"), 1)
        self.assertEqual(output.count("blog-post"), 1)
        self.assertIn('engagement.js?v=newjs', output)
        self.assertIn('<script>const example = "<head>";</script>', output)

    def test_index_gets_styles_but_no_article_widgets(self):
        output = wire_html('<html><head></head><body>Index</body></html>', None, "css123", "js456")
        self.assertIn('href="blog/style.css?v=css123"', output)
        self.assertNotIn("engagement.js", output)

    def test_missing_article_structure_is_reported(self):
        with self.assertRaisesRegex(ValueError, "main element"):
            wire_html('<html><head></head><body><h1>Missing main</h1></body></html>', "future", "css", "js")


if __name__ == "__main__":
    unittest.main()