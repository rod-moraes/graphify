import os
import unittest
import tempfile
import sys
import textwrap
from pathlib import Path

from graphify.extract import _make_id, _file_stem
from graphify.extractors.dart import _parse_dartdoc, extract_dart
from graphify.extractors.resolution import (
    _DART_PACKAGE_INDEX_CACHE,
    _resolve_dart_import_target,
)


class TestDart(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_universal_generic_syntax_extraction(self):
        """Test that the universal parser successfully extracts generic relationships, annotations, extensions, classes, and generic calls."""
        code_content = textwrap.dedent("""
        import 'package:flutter/material.dart';
        import 'package:flutter_bloc/flutter_bloc.dart';
        import 'package:injectable/injectable.dart';
        export 'package:flutter_bloc/flutter_bloc.dart';

        // 1. Class declarations with generics, inheritance, and implements
        @injectable
        @HiveType(typeId: 10)
        class UserBloc extends Bloc<UserEvent, UserState> with MyMixin implements Disposable {
          UserBloc() : super(InitialState());
        }


        // 2. Enum declarations
        @jsonSerializable
        enum UserRole { admin, user }

        // 3. Extensions
        extension StringExtensions on String {
          bool get isEmail => contains('@');
        }

        // 4. Top-level variables
        final authServiceProvider = Provider<AuthService>((ref) => AuthService());
        final myData = 42;

        // 5. Generic method invocations (automatically catches GetIt, Provider, BlocProvider, InheritedWidget!)
        void checkDependencies(BuildContext context) {
          final custom = context.dependOnInheritedWidgetOfExactType<CustomService>();
          final auth = context.read<AuthService>();
          final bloc = BlocProvider.of<UserBloc>(context);
          final getItService = GetIt.I<DatabaseService>();
          final locatorService = locator<api.NetworkFactory>();

        }
        """)

        file_path = self.temp_path / "test_app_bloc.dart"
        file_path.write_text(code_content, encoding="utf-8")

        result = extract_dart(file_path)

        self.assertIn("nodes", result)
        self.assertIn("edges", result)

        nodes = result["nodes"]
        edges = result["edges"]

        # A. File node check
        file_node = next(
            (n for n in nodes if n["file_type"] == "code" and n["label"] == "test_app_bloc.dart"),
            None,
        )
        self.assertIsNotNone(file_node)
        self.assertEqual(file_node["source_file"], str(file_path))

        # B. Class & Enum extraction check
        user_bloc_node = next((n for n in nodes if n["label"] == "UserBloc"), None)
        self.assertIsNotNone(user_bloc_node)
        self.assertEqual(user_bloc_node["source_file"], str(file_path))

        user_role_node = next((n for n in nodes if n["label"] == "UserRole"), None)
        self.assertIsNotNone(user_role_node)

        # C. Inherits & Generics
        # Inherits Bloc (Should be global ID "bloc" without stem, source_file is None)
        inherits_bloc = next(
            (
                e
                for e in edges
                if e["source"] == user_bloc_node["id"] and e["relation"] == "inherits"
            ),
            None,
        )
        self.assertIsNotNone(inherits_bloc)
        self.assertEqual(inherits_bloc["target"], "bloc")

        bloc_node = next((n for n in nodes if n["id"] == "bloc"), None)
        self.assertIsNotNone(bloc_node)
        self.assertIsNone(bloc_node["source_file"])

        # References UserEvent, UserState generics (Should be global IDs without stem, source_file is None)
        ref_event = next(
            (
                e
                for e in edges
                if e["source"] == user_bloc_node["id"]
                and e["relation"] == "references"
                and e["target"] == "userevent"
            ),
            None,
        )
        self.assertIsNotNone(ref_event)

        event_node = next((n for n in nodes if n["id"] == "userevent"), None)
        self.assertIsNotNone(event_node)
        self.assertIsNone(event_node["source_file"])

        ref_state = next(
            (
                e
                for e in edges
                if e["source"] == user_bloc_node["id"]
                and e["relation"] == "references"
                and e["target"] == "userstate"
            ),
            None,
        )
        self.assertIsNotNone(ref_state)

        # D. Generic Class Annotations (Should be global annotation ID, source_file is None)
        injectable_annotation = next((n for n in nodes if n["label"] == "@injectable"), None)
        self.assertIsNotNone(injectable_annotation)
        self.assertEqual(injectable_annotation["id"], "annotation_injectable")
        self.assertIsNone(injectable_annotation["source_file"])

        configures_injectable = next(
            (
                e
                for e in edges
                if e["source"] == user_bloc_node["id"]
                and e["target"] == injectable_annotation["id"]
                and e["relation"] == "configures"
            ),
            None,
        )
        self.assertIsNotNone(configures_injectable)

        # Mixin check: `with MyMixin` → mixes_in (not implements)
        ref_mixin = next(
            (
                e
                for e in edges
                if e["source"] == user_bloc_node["id"]
                and e["target"] == _make_id("MyMixin")
                and e["relation"] == "mixes_in"
            ),
            None,
        )
        self.assertIsNotNone(ref_mixin)

        # Interface check: `implements Disposable` → implements (not mixes_in)
        ref_disposable = next(
            (
                e
                for e in edges
                if e["source"] == user_bloc_node["id"]
                and e["relation"] == "implements"
                and e["target"] == _make_id("Disposable")
            ),
            None,
        )
        self.assertIsNotNone(ref_disposable)

        # Confirm no implements edge targets MyMixin, no mixes_in edge targets Disposable
        bad_mixin_implements = next(
            (
                e
                for e in edges
                if e["source"] == user_bloc_node["id"]
                and e["target"] == _make_id("MyMixin")
                and e["relation"] == "implements"
            ),
            None,
        )
        self.assertIsNone(bad_mixin_implements)

        bad_disposable_mixes_in = next(
            (
                e
                for e in edges
                if e["source"] == user_bloc_node["id"]
                and e["target"] == _make_id("Disposable")
                and e["relation"] == "mixes_in"
            ),
            None,
        )
        self.assertIsNone(bad_disposable_mixes_in)

        # E. Extensions (target class string should be global without stem, source_file is None)
        ext_node = next((n for n in nodes if n["label"] == "StringExtensions"), None)
        self.assertIsNotNone(ext_node)

        extends_string = next(
            (e for e in edges if e["source"] == ext_node["id"] and e["relation"] == "extends"), None
        )
        self.assertIsNotNone(extends_string)
        self.assertEqual(extends_string["target"], "string")

        # F. Variable declarations
        provider_var = next((n for n in nodes if n["label"] == "authServiceProvider"), None)
        self.assertIsNotNone(provider_var)

        # G. Universal Generic Invocation mappings (Auto-resolved without hardcoding packages!)
        ref_custom = next(
            (
                e
                for e in edges
                if e["source"] == file_node["id"]
                and e["target"] == "customservice"
                and e["relation"] == "references"
            ),
            None,
        )
        self.assertIsNotNone(ref_custom)

        custom_node = next((n for n in nodes if n["id"] == "customservice"), None)
        self.assertIsNotNone(custom_node)
        self.assertIsNone(custom_node["source_file"])

        ref_net = next(
            (
                e
                for e in edges
                if e["source"] == file_node["id"]
                and e["target"] == "networkfactory"
                and e["relation"] == "references"
            ),
            None,
        )
        self.assertIsNotNone(ref_net)

        # H. Imports and Exports (Should have global ID, source_file is None)
        import_node = next((n for n in nodes if n["id"] == "package_flutter_material_dart"), None)
        self.assertIsNotNone(import_node)
        self.assertIsNone(import_node["source_file"])
        self.assertEqual(import_node["label"], "package:flutter/material.dart")

        export_node = next(
            (n for n in nodes if n["id"] == "package_flutter_bloc_flutter_bloc_dart"), None
        )
        self.assertIsNotNone(export_node)
        self.assertIsNone(export_node["source_file"])
        self.assertEqual(export_node["label"], "package:flutter_bloc/flutter_bloc.dart")

        export_edge = next(
            (
                e
                for e in edges
                if e["source"] == file_node["id"]
                and e["target"] == export_node["id"]
                and e["relation"] == "exports"
            ),
            None,
        )
        self.assertIsNotNone(export_edge)

    def test_advanced_dart_features(self):
        """Test complex Dart 3+ syntax and precise Riverpod/Bloc mappings."""
        code_content = textwrap.dedent("""
        import 'package:riverpod/riverpod.dart';

        # 1. Combined Modifiers & Mixin Class
        abstract base class MyBaseClass {}
        abstract interface class MyInterface {}
        mixin class MyMixinClass {}

        # 2. Riverpod Functional & Class Providers with Codegen
        @riverpod
        class MyNotifier extends _$MyNotifier {
          @override
          String build() {
            ref.watch(anotherProvider);
            return "hello";
          }
        }

        @riverpod
        String myValue(MyValueRef ref) {
          return "world";
        }

        # 3. Late & Non-Initialized Final Fields
        class MyModel {
          late final String lateField;
          final int noInitField;
          final String initField = "init";
        }

        # 4. Records & Pattern Matching in variables
        final (int, String) typedRecord = (1, "one");
        var (recA, recB) = (10, 20);

        # 5. Records in method returns & switch expressions
        (double, double) getCoordinates() {
            var localVal = switch (typedRecord) {
              (int a, String b) => (1.0, 2.0),
              _ => (0.0, 0.0),
            };
            return localVal;
        }

        # 6. Bloc constructor event registration & emission
        class AuthBloc extends Bloc<AuthEvent, AuthState> {
          AuthBloc() : super(AuthInitial()) {
            on<AuthLogin>((event, emit) {
              emit(AuthLoading());
            });
            on<AuthLogout>((event, emit) {
              yield AuthSuccess();
            });
          }
        }

        # 7. Widget Bloc trigger & bindings
        class HomeWidget {
          void triggerLogin(BuildContext context) {
            context.read<AuthBloc>().add(AuthLogin());
          }
        }
        """)

        file_path = self.temp_path / "test_advanced.dart"
        file_path.write_text(code_content, encoding="utf-8")

        result = extract_dart(file_path)

        self.assertIn("nodes", result)
        self.assertIn("edges", result)

        nodes = result["nodes"]
        edges = result["edges"]

        # Check classes
        base_class = next((n for n in nodes if n["label"] == "MyBaseClass"), None)
        self.assertIsNotNone(base_class)

        interface_class = next((n for n in nodes if n["label"] == "MyInterface"), None)
        self.assertIsNotNone(interface_class)

        mixin_class = next((n for n in nodes if n["label"] == "MyMixinClass"), None)
        self.assertIsNotNone(mixin_class)
        # Ensure we didn't mistakenly capture a node named "class"
        class_false_positive = next((n for n in nodes if n["label"] == "class"), None)
        self.assertIsNone(class_false_positive)

        # Check late & final fields
        late_field = next((n for n in nodes if n["label"] == "lateField"), None)
        self.assertIsNotNone(late_field)

        no_init_field = next((n for n in nodes if n["label"] == "noInitField"), None)
        self.assertIsNotNone(no_init_field)

        init_field = next((n for n in nodes if n["label"] == "initField"), None)
        self.assertIsNotNone(init_field)

        # Check records & destructuring
        typed_rec = next((n for n in nodes if n["label"] == "typedRecord"), None)
        self.assertIsNotNone(typed_rec)

        rec_a = next((n for n in nodes if n["label"] == "recA"), None)
        self.assertIsNotNone(rec_a)
        rec_b = next((n for n in nodes if n["label"] == "recB"), None)
        self.assertIsNotNone(rec_b)

        # Ensure deep nested variable switch-expression 'localVal' is not extracted as a top-level define
        local_val = next((n for n in nodes if n["label"] == "localVal"), None)
        self.assertIsNone(local_val)

        # Check record-returning method
        get_coord = next((n for n in nodes if n["label"] == "getCoordinates"), None)
        self.assertIsNotNone(get_coord)

        # Check Riverpod codegen defines
        mynotifier_provider = next((n for n in nodes if n["label"] == "myNotifierProvider"), None)
        self.assertIsNotNone(mynotifier_provider)

        myvalue_provider = next((n for n in nodes if n["label"] == "myValueProvider"), None)
        self.assertIsNotNone(myvalue_provider)

        # Check Riverpod watcher references
        ref_edge = next(
            (
                e
                for e in edges
                if e["target"] == "anotherprovider" and e["relation"] == "references"
            ),
            None,
        )
        self.assertIsNotNone(ref_edge)

        # Check Bloc constructor events & emissions
        login_edge = next(
            (e for e in edges if e["target"] == "authlogin" and e["context"] == "bloc_event"), None
        )
        self.assertIsNotNone(login_edge)

        emit_edge = next(
            (e for e in edges if e["target"] == "authloading" and e["context"] == "emit_state"),
            None,
        )
        self.assertIsNotNone(emit_edge)

        # Check Widget Bloc trigger
        trigger_edge = next(
            (e for e in edges if e["target"] == "authlogin" and e["context"] == "bloc_add_event"),
            None,
        )
        self.assertIsNotNone(trigger_edge)

        lookup_edge = next(
            (e for e in edges if e["target"] == "authbloc" and e["context"] == "bloc_lookup"), None
        )
        self.assertIsNotNone(lookup_edge)

    def test_namespace_and_spaced_generics(self):
        """Test that the parser successfully handles namespaces in extends/implements, and spaces/commas in nested generic variables and methods."""
        code_content = textwrap.dedent("""
        class MyWidget extends foo.Bar<Map<String, int>> implements ui.Widget, db.Model {}

        final Map<String, int> myVar = 10;
        const List<Map<String, int>> myList = [];
        late final auth.AuthService authService;

        Map<String, Map<String, int>> myMethod(String a) {}
        auth.AuthService init() {}
        """)

        file_path = self.temp_path / "test_namespaces.dart"
        file_path.write_text(code_content, encoding="utf-8")

        result = extract_dart(file_path)
        nodes = result["nodes"]
        edges = result["edges"]

        # 1. Namespaced Extends/Implements
        widget_node = next((n for n in nodes if n["label"] == "MyWidget"), None)
        self.assertIsNotNone(widget_node)

        # Base class should be 'foo.Bar' -> normalized to 'foo_bar' or 'bar'
        extends_edge = next(
            (e for e in edges if e["source"] == widget_node["id"] and e["relation"] == "inherits"),
            None,
        )
        self.assertIsNotNone(extends_edge)
        self.assertNotEqual(extends_edge["target"], "foo")  # Ensure it didn't clip

        # 2. Spaced Generics in Variables
        self.assertIsNotNone(next((n for n in nodes if n["label"] == "myVar"), None))
        self.assertIsNotNone(next((n for n in nodes if n["label"] == "myList"), None))
        self.assertIsNotNone(next((n for n in nodes if n["label"] == "authService"), None))

        # 3. Spaced Generics & Namespaces in Methods
        self.assertIsNotNone(next((n for n in nodes if n["label"] == "myMethod"), None))
        self.assertIsNotNone(next((n for n in nodes if n["label"] == "init"), None))

    def test_dart_and_flutter_specifics(self):
        """Test typedefs, mixin on, factories, constructor DI types, and universal navigation."""
        code_content = textwrap.dedent("""
        mixin AuthMixin on BaseWidget {}
        typedef JsonMap = Map<String, dynamic>;
        extension type UserId(int value) implements Object {}
        
        class MyService {
          final AuthService api;
          MyService(this.api);
          
          factory MyService.fromJson() {}
          
          void navigate(BuildContext context) {
            context.go('/home');
            Navigator.pushNamed(context, Routes.login);
            context.router.push(ProfileRoute());
          }
        }
        """)

        file_path = self.temp_path / "test_specifics.dart"
        file_path.write_text(code_content, encoding="utf-8")

        result = extract_dart(file_path)
        nodes = result["nodes"]
        edges = result["edges"]

        # 1. Mixin 'on' relation
        auth_mixin = next((n for n in nodes if n["label"] == "AuthMixin"), None)
        self.assertIsNotNone(auth_mixin)
        inherits_base = next(
            (
                e
                for e in edges
                if e["source"] == auth_mixin["id"]
                and e["relation"] == "inherits"
                and e["target"] == "basewidget"
            ),
            None,
        )
        self.assertIsNotNone(inherits_base)

        # 2. Typedefs
        json_map = next((n for n in nodes if n["label"] == "JsonMap"), None)
        self.assertIsNotNone(json_map)

        # 3. Variable DI Type (AuthService)
        api_var = next((n for n in nodes if n["label"] == "api"), None)
        self.assertIsNotNone(api_var)
        ref_auth = next(
            (
                e
                for e in edges
                if e["target"] == "authservice"
                and e["relation"] == "references"
                and e["context"] == "variable_type"
            ),
            None,
        )
        self.assertIsNotNone(ref_auth)

        # 4. Factories
        from_json = next((n for n in nodes if n["label"] == "fromJson"), None)
        self.assertIsNotNone(from_json)

        # 5. Universal Navigation
        nav_home = next(
            (e for e in edges if e["relation"] == "navigates" and e["context"] == "route_path"),
            None,
        )
        self.assertIsNotNone(nav_home)
        nav_login = next(
            (e for e in edges if e["relation"] == "navigates" and e["context"] == "route_const"),
            None,
        )
        self.assertIsNotNone(nav_login)
        nav_profile = next(
            (e for e in edges if e["relation"] == "navigates" and e["context"] == "route_object"),
            None,
        )
        self.assertIsNotNone(nav_profile)

        # 6. Extension Types
        user_id = next((n for n in nodes if n["label"] == "UserId"), None)
        self.assertIsNotNone(user_id)
        impl_obj = next(
            (
                e
                for e in edges
                if e["source"] == user_id["id"]
                and e["relation"] == "implements"
                and e["target"] == "object"
            ),
            None,
        )
        self.assertIsNotNone(impl_obj)

    def test_roadmap_bug_fixes(self):
        """Test all 5 roadmap bug fixes (Bug A, B, C, D, E)."""
        # Create parent and part child files to test Bug D (Part of file redirect)
        parent_file = self.temp_path / "parent_lib.dart"
        parent_file.write_text("library parent_lib;\npart 'child_part.dart';", encoding="utf-8")

        child_code = textwrap.dedent("""
        part of 'parent_lib.dart';
        
        class ChildClass extends Bloc<Pair<UserEvent, MyState>, State> {}
        
        var User(name: myVar, age: myAge) = user;

        void runDI(BuildContext context) {
            final repo = locator<Repository<User>>();
            context.go('/home?id=123&type=auth');
        }
        """)
        child_file = self.temp_path / "child_part.dart"
        child_file.write_text(child_code, encoding="utf-8")

        # Parse child file and verify redirect
        result = extract_dart(child_file)
        nodes = result["nodes"]
        edges = result["edges"]

        # A. Bug D redirect: the part keeps its own file node (so it can be looked
        # up by name), but its symbols are redirected to the parent library below.
        child_node = next((n for n in nodes if n["label"] == "child_part.dart"), None)
        self.assertIsNotNone(child_node)
        self.assertEqual(child_node["id"], _make_id(str(child_file)))

        # B. Check that defines edge source is parent file ID.
        # Minted from the path as PASSED, not from its resolution: the parent's own
        # extraction below mints its file node the same way, and on a platform where the
        # two differ (macOS /var -> /private/var) resolving here put the part's symbols in
        # a different id namespace than the library's own (#3522).
        parent_fid = _make_id(str(parent_file))
        child_class = next((n for n in nodes if n["label"] == "ChildClass"), None)
        self.assertIsNotNone(child_class)

        def_edge = next(
            (e for e in edges if e["target"] == child_class["id"] and e["relation"] == "defines"),
            None,
        )
        self.assertIsNotNone(def_edge)
        self.assertEqual(def_edge["source"], parent_fid)
        # ... and that id is the one the parent file itself produces, so the library and
        # its parts occupy ONE namespace rather than two.
        parent_nodes = extract_dart(parent_file)["nodes"]
        parent_file_node = next(n for n in parent_nodes if n["label"] == "parent_lib.dart")
        self.assertEqual(def_edge["source"], parent_file_node["id"])

        # C. Bug A safe generic inheritance commas split: check referenced generics
        # Bloc<Pair<UserEvent, MyState>, State> should reference 'Pair<UserEvent, MyState>' and 'State'
        # 'Pair<UserEvent, MyState>' will be clean matched to 'Pair' node
        pair_node = next((n for n in nodes if n["id"] == "pair"), None)
        self.assertIsNotNone(pair_node)
        state_node = next((n for n in nodes if n["id"] == "state"), None)
        self.assertIsNotNone(state_node)
        # Ensure 'MyState>' or 'UserEvent' are NOT mistakenly generated as top-level generic reference nodes from broken comma-split!
        bad_node1 = next((n for n in nodes if "mystate" in n["id"]), None)
        self.assertIsNone(bad_node1)

        # D. Bug B double generics DI lookup: locator<Repository<User>>()
        repo_node = next((n for n in nodes if n["id"] == "repository"), None)
        self.assertIsNotNone(repo_node)

        # E. Bug E object destructuring variables: myVar, myAge
        self.assertIsNotNone(next((n for n in nodes if n["label"] == "myVar"), None))
        self.assertIsNotNone(next((n for n in nodes if n["label"] == "myAge"), None))

        # Ensure "name: myVar" or ":myVar" are NOT registered as variables!
        self.assertIsNone(
            next((n for n in nodes if "name" in n["label"] or "age" in n["label"]), None)
        )

        # F. Bug C GoRouter query parameter route mapping
        nav_edge = next(
            (e for e in edges if e["relation"] == "navigates" and e["context"] == "route_path"),
            None,
        )
        self.assertIsNotNone(nav_edge)
        self.assertEqual(nav_edge["target"], "route_home_id_123_type_auth")

    def test_source_location_matches_declaration_line(self):
        """#3365: every declared node must carry its real line, not None."""
        code = textwrap.dedent("""\
        class Greeter {
          final String name;
          Greeter(this.name);

          String greet() {
            return 'hello $name';
          }
        }

        int add(int a, int b) => a + b;
        """)
        path = self.temp_path / "sample.dart"
        path.write_text(code, encoding="utf-8")
        result = extract_dart(path)
        loc_by_label = {n["label"]: n["source_location"] for n in result["nodes"]}
        self.assertEqual(loc_by_label["Greeter"], "L1")
        self.assertEqual(loc_by_label["greet"], "L5")
        self.assertEqual(loc_by_label["add"], "L10")
        # The file node itself has no single line, unlike every other extractor.
        self.assertIsNone(loc_by_label["sample.dart"])

    def test_source_location_survives_a_leading_multiline_comment(self):
        """#3365 trap: blanking a comment must preserve its newline count, or
        every line number after it is undercounted by the comment's height."""
        code = textwrap.dedent("""\
        /*
         * A multi-line header comment.
         * It spans several lines.
         */
        class AfterComment {
          void method() {}
        }
        """)
        path = self.temp_path / "commented.dart"
        path.write_text(code, encoding="utf-8")
        result = extract_dart(path)
        loc_by_label = {n["label"]: n["source_location"] for n in result["nodes"]}
        self.assertEqual(loc_by_label["AfterComment"], "L5")
        self.assertEqual(loc_by_label["method"], "L6")

    def test_source_location_on_edges_not_just_nodes(self):
        """#3365 follow-up: edges attributed to a declaration must also carry a
        line, not just the nodes at either end."""
        code = textwrap.dedent("""\
        class Base {}

        class Child extends Base {
          void run() {}
        }
        """)
        path = self.temp_path / "inherit.dart"
        path.write_text(code, encoding="utf-8")
        result = extract_dart(path)
        inherits = next(e for e in result["edges"] if e["relation"] == "inherits")
        self.assertEqual(inherits["source_location"], "L3")


    def test_part_of_ids_stay_in_the_callers_path_space(self):
        """#3522: a part file's symbols must share the library's id namespace.

        `extract_dart` was resolving the `part of` target to an absolute path before
        minting ids, while every non-part file minted from the path it was called with.
        Called with relative paths, one Dart library then occupied two id namespaces: the
        part's symbols carried an absolute-derived prefix that encoded the machine's
        directory layout, and `extract`'s id-canonicalization pass could not repair them
        (its remap keys come from the item's own `source_file`, which is the child).
        """
        lib_dir = self.temp_path / "lib" / "core" / "settlement"
        lib_dir.mkdir(parents=True)
        (lib_dir / "settlement.dart").write_text(
            "library settlement;\npart 'derive.dart';\n\nclass Settlement {}\n", encoding="utf-8")
        (lib_dir / "derive.dart").write_text(
            "part of 'settlement.dart';\n\nclass DeriveHelper {}\n", encoding="utf-8")

        cwd = Path.cwd()
        os.chdir(self.temp_path)
        try:
            rel = Path("lib/core/settlement")
            library_nodes = extract_dart(rel / "settlement.dart")["nodes"]
            part = extract_dart(rel / "derive.dart")
        finally:
            os.chdir(cwd)

        library_id = next(n for n in library_nodes if n["label"] == "settlement.dart")["id"]
        self.assertEqual(library_id, "lib_core_settlement_settlement_dart")

        helper = next(n for n in part["nodes"] if n["label"] == "DeriveHelper")
        defines = next(e for e in part["edges"]
                       if e["target"] == helper["id"] and e["relation"] == "defines")
        # One namespace: the part's defines edge lands on the library's own file node, and
        # no id carries the absolute prefix.
        self.assertEqual(defines["source"], library_id)
        self.assertTrue(helper["id"].startswith("lib_core_settlement_settlement_"), helper["id"])
        absolute_marker = _make_id(str(self.temp_path)).split("_")[0]
        for node in part["nodes"]:
            self.assertFalse(node["id"].startswith(absolute_marker + "_"), node["id"])

    def test_part_of_ids_are_canonical_through_extract_with_absolute_paths(self):
        """#3522: the CLI hands `extract` absolute paths. A part file's symbols are minted
        under its library's prefix, so the id-canonicalization pass has to look that prefix
        up through the library, not through the part named by their `source_file`, or the
        persisted ids keep the machine's directory layout. That has to hold when the part is
        re-extracted on its own too, as an incremental update does."""
        from unittest import mock

        from graphify.extract import extract

        # The regex extractor mints these ids, so it has to be the one that runs.
        without_grammar = mock.patch("graphify.extractors.dart_ts._load_language", return_value=None)
        without_grammar.start()
        self.addCleanup(without_grammar.stop)
        root = self.temp_path / "proj"
        lib_dir = root / "lib" / "core" / "settlement"
        lib_dir.mkdir(parents=True)
        library = lib_dir / "settlement.dart"
        library.write_text(
            "library settlement;\npart 'derive.dart';\n\nclass Settlement {}\n", encoding="utf-8")
        part = lib_dir / "derive.dart"
        part.write_text("part of 'settlement.dart';\n\nclass DeriveHelper {}\n", encoding="utf-8")
        absolute_marker = _make_id(str(root))

        for batch in ([library, part], [part]):
            result = extract(batch, cache_root=self.temp_path / "cache", root=root,
                             parallel=False)
            helper = next(n for n in result["nodes"] if n["label"] == "DeriveHelper")
            self.assertEqual(helper["id"], "lib_core_settlement_settlement_derivehelper")
            for node in result["nodes"]:
                self.assertNotIn(absolute_marker, node["id"], (batch, node))
                self.assertNotIn("_id_scope_file", node, (batch, node))
            for edge in result["edges"]:
                self.assertNotIn(absolute_marker, edge["source"], (batch, edge))
                self.assertNotIn(absolute_marker, edge["target"], (batch, edge))

    def test_part_file_keeps_its_own_node(self):
        """A `part of` file is a real source file: it must be findable by name and
        linked to its library and its declarations, while those declarations keep
        the library's id namespace (Bug D redirect)."""
        lib_file = self.temp_path / "settlement.dart"
        lib_file.write_text("part 'derive.dart';\n\nclass Settlement {}\n", encoding="utf-8")
        part_file = self.temp_path / "derive.dart"
        part_file.write_text(textwrap.dedent("""\
            part of 'settlement.dart';

            class DeriveHelper {}

            void deriveAll() {}
            """), encoding="utf-8")

        result = extract_dart(part_file)
        lib_nid = _make_id(str(lib_file))
        part_nid = _make_id(str(part_file))

        part_node = next(n for n in result["nodes"] if n["id"] == part_nid)
        self.assertEqual(part_node["label"], "derive.dart")
        self.assertEqual(part_node["source_file"], str(part_file))

        includes = [e for e in result["edges"] if e["relation"] == "includes"]
        self.assertEqual([(e["source"], e["target"]) for e in includes], [(lib_nid, part_nid)])
        self.assertEqual(includes[0]["source_location"], "L1")

        defined = {e["target"] for e in result["edges"]
                   if e["source"] == lib_nid and e["relation"] == "defines"}
        contained = {e["target"] for e in result["edges"]
                     if e["source"] == part_nid and e["relation"] == "contains"}
        labels = {n["id"]: n["label"] for n in result["nodes"]}
        self.assertEqual({labels[t] for t in defined}, {"DeriveHelper", "deriveAll"})
        self.assertEqual(contained, defined)
        # Ids stay in the library's namespace: nothing is minted under the part's stem.
        part_stem = _make_id(_file_stem(part_file))
        for nid in defined:
            self.assertFalse(nid.startswith(part_stem + "_"), nid)

    def test_conditional_uris_emit_every_branch(self):
        """A configurable export/import must link every platform branch, not only
        the default URI; a string literal inside the condition is not a URI."""
        code = textwrap.dedent("""\
        import 'conn_stub.dart'
            if (dart.library.io) 'conn_io.dart'
            if (dart.library.js_interop) 'conn_web.dart';
        import 'flags.dart' if (app.flavor == 'prod') 'flags_prod.dart';
        export 'service_stub.dart' if (dart.library.io) "service_io.dart";
        """)
        path = self.temp_path / "facade.dart"
        path.write_text(code, encoding="utf-8")
        result = extract_dart(path)
        file_nid = _make_id(str(path))

        def targets(relation, context):
            return {
                e["target"]
                for e in result["edges"]
                if e["source"] == file_nid
                and e["relation"] == relation
                and e.get("context") == context
            }

        self.assertEqual(targets("imports", None), {_make_id("conn_stub.dart"), _make_id("flags.dart")})
        self.assertEqual(
            targets("imports", "conditional_uri"),
            {_make_id("conn_io.dart"), _make_id("conn_web.dart"), _make_id("flags_prod.dart")},
        )
        self.assertEqual(targets("exports", None), {_make_id("service_stub.dart")})
        self.assertEqual(targets("exports", "conditional_uri"), {_make_id("service_io.dart")})
        labels = {n["label"] for n in result["nodes"]}
        self.assertNotIn("prod", labels)
        loc = {
            e["target"]: e["source_location"]
            for e in result["edges"]
            if e["relation"] in ("imports", "exports")
        }
        self.assertEqual(loc[_make_id("conn_web.dart")], "L3")
        self.assertEqual(loc[_make_id("service_io.dart")], "L5")

    def test_anonymous_extension_is_detected(self):
        """An unnamed `extension on Type { ... }` must mint a node and an
        `extends` edge, exactly like a named extension does; the fallback
        label it already carried for this case never actually matched."""
        code = textwrap.dedent("""
        extension on String {
          String shout() => toUpperCase();
        }
        """)
        path = self.temp_path / "shout.dart"
        path.write_text(code, encoding="utf-8")
        result = extract_dart(path)

        ext_node = next((n for n in result["nodes"] if n["label"] == "Extension on String"), None)
        self.assertIsNotNone(ext_node)

        extends_string = next(
            (e for e in result["edges"] if e["source"] == ext_node["id"] and e["relation"] == "extends"),
            None,
        )
        self.assertIsNotNone(extends_string)
        self.assertEqual(extends_string["target"], "string")

    def test_named_extension_is_unaffected(self):
        """A control for the fix above: a named extension must still resolve
        exactly as before, not fall into the anonymous-fallback label."""
        code = textwrap.dedent("""
        extension StringExtensions on String {
          String whisper() => toLowerCase();
        }
        """)
        path = self.temp_path / "whisper.dart"
        path.write_text(code, encoding="utf-8")
        result = extract_dart(path)

        ext_node = next((n for n in result["nodes"] if n["label"] == "StringExtensions"), None)
        self.assertIsNotNone(ext_node)
        self.assertIsNone(next((n for n in result["nodes"] if "anonymous_extension" in n["id"]), None))

    def test_mixin_on_clause_with_multiple_superclass_constraints(self):
        """A mixin's `on` clause may list several superclass constraints,
        comma-separated (`mixin Foo on A, B {}`); every one of them must get
        an `inherits` edge, not just the first."""
        code = textwrap.dedent("""
        mixin Selectable on Comparable<Selectable>, State<WidgetState> {
          void select() {}
        }
        """)
        path = self.temp_path / "selectable.dart"
        path.write_text(code, encoding="utf-8")
        result = extract_dart(path)

        mixin_node = next((n for n in result["nodes"] if n["label"] == "Selectable"), None)
        self.assertIsNotNone(mixin_node)

        inherits_targets = {
            e["target"] for e in result["edges"]
            if e["source"] == mixin_node["id"] and e["relation"] == "inherits"
        }
        self.assertEqual(inherits_targets, {"comparable", "state"})

        # The generic argument of the dropped second constraint must still
        # surface as a reference, exactly like the first constraint's does.
        ref_targets = {
            e["target"] for e in result["edges"]
            if e["source"] == mixin_node["id"] and e["relation"] == "references"
        }
        self.assertIn("widgetstate", ref_targets)

    def test_mixin_on_clause_with_single_superclass_constraint_is_unaffected(self):
        """A control for the fix above: a mixin with only one `on` superclass
        constraint must still resolve exactly as before."""
        code = textwrap.dedent("""
        mixin AuthMixin on BaseWidget {}
        """)
        path = self.temp_path / "auth_mixin.dart"
        path.write_text(code, encoding="utf-8")
        result = extract_dart(path)

        mixin_node = next((n for n in result["nodes"] if n["label"] == "AuthMixin"), None)
        self.assertIsNotNone(mixin_node)

        inherits = [
            e for e in result["edges"]
            if e["source"] == mixin_node["id"] and e["relation"] == "inherits"
        ]
        self.assertEqual([e["target"] for e in inherits], ["basewidget"])

    def test_dartdoc_extraction(self):
        """Dartdoc (///) survives comment stripping: full prose lands on nodes, and
        See also / {@tool} / {@template}-{@macro} become edges."""
        code_content = textwrap.dedent("""
        /// Material Design button collection.
        library;

        import 'package:flutter/material.dart';

        /// {@template app.buttons.onPressed}
        /// Called when the button is tapped.
        /// {@end-template}
        const double kButtonHeight = 48.0;

        /// A Material Design floating action button.
        ///
        /// A circular icon button that hovers over content to promote a primary
        /// action, most commonly used in the [Scaffold.floatingActionButton] field.
        ///
        /// {@macro app.buttons.onPressed}
        ///
        /// {@tool dartpad}
        /// This example shows a [MyFab] in its usual position.
        ///
        /// ** See code in examples/api/lib/material/my_fab/my_fab.0.dart **
        /// {@end-tool}
        ///
        /// See also:
        ///
        ///  * [Scaffold], in which floating action buttons typically live.
        ///  * [showDialog], the dialog helper declared below.
        ///  * [onPressed], a member reference that must not become a node.
        ///  * <https://m3.material.io/components/floating-action-button>
        class MyFab extends StatelessWidget {
          const MyFab({super.key});
        }

        /// Shows a Material dialog.
        Future<void> showDialog() async {}

        class Undocumented extends StatelessWidget {}
        """)

        file_path = self.temp_path / "my_fab.dart"
        file_path.write_text(code_content, encoding="utf-8")

        result = extract_dart(file_path)
        nodes = result["nodes"]
        edges = result["edges"]
        by_label = {n["label"]: n for n in nodes}

        # A. Library-level dartdoc lands on the file node.
        self.assertEqual(by_label["my_fab.dart"]["doc"], "Material Design button collection.")

        # B. The class keeps its WHOLE prose, paragraphs and all, with [refs]
        #    unwrapped and directives removed.
        fab = by_label["MyFab"]
        self.assertEqual(
            fab["doc"],
            "A Material Design floating action button.\n\n"
            "A circular icon button that hovers over content to promote a primary "
            "action, most commonly used in the Scaffold.floatingActionButton field.\n\n"
            "This example shows a MyFab in its usual position.",
        )

        # C. Top-level function and variable docs are attached too.
        self.assertEqual(by_label["showDialog"]["doc"], "Shows a Material dialog.")
        self.assertIn("doc", by_label["kButtonHeight"])

        # D. An undocumented declaration carries no doc key at all.
        self.assertNotIn("doc", by_label["Undocumented"])

        # E. See also: entries become references edges, tagged as dartdoc.
        see_also = {
            e["target"]
            for e in edges
            if e["source"] == fab["id"] and e.get("context") == "dartdoc_see_also"
        }
        self.assertIn(_make_id("Scaffold"), see_also)
        # A lowercase entry resolves only when this file declares it.
        self.assertIn(_make_id(_file_stem(file_path), "showDialog"), see_also)
        # A bare member reference resolves to nothing and must be dropped.
        self.assertNotIn(_make_id("onPressed"), see_also)
        self.assertNotIn(_make_id(_file_stem(file_path), "onPressed"), see_also)

        # F. {@tool} sample paths become edges to the example file.
        sample = next((e for e in edges if e.get("context") == "dartdoc_sample"), None)
        self.assertIsNotNone(sample)
        self.assertEqual(sample["source"], fab["id"])
        self.assertEqual(
            sample["target"], _make_id("examples/api/lib/material/my_fab/my_fab.0.dart")
        )

        # G. {@template} is defined once and {@macro} references the same node,
        #    so doc reuse is traversable across files.
        template_nid = _make_id("dartdoc", "app.buttons.onPressed")
        template_def = next(
            (
                e
                for e in edges
                if e["target"] == template_nid and e.get("context") == "dartdoc_template"
            ),
            None,
        )
        self.assertIsNotNone(template_def)
        self.assertEqual(template_def["relation"], "defines")

        macro_ref = next(
            (
                e
                for e in edges
                if e["target"] == template_nid and e.get("context") == "dartdoc_macro"
            ),
            None,
        )
        self.assertIsNotNone(macro_ref)
        self.assertEqual(macro_ref["source"], fab["id"])
        self.assertEqual(macro_ref["relation"], "references")

    def test_dartdoc_binds_to_the_declaration_below_it(self):
        """A block attaches at the granularity of what it sits above: class,
        constructor, constructor parameter, field, method."""
        code_content = textwrap.dedent("""
        /// A tappable card.
        class Card extends StatelessWidget {
          /// Creates a card.
          const Card({
            super.key,
            /// The surface color.
            this.color,
            /// Called on tap.
            required this.onTap,
            /// How far the content is inset.
            double padding = 8.0,
          });

          /// Creates a card from JSON.
          factory Card.fromJson(Map<String, dynamic> json) => const Card();

          /// Internal, test-only.
          const Card._();

          /// The resolved surface color.
          final Color? color;

          /// Builds the card.
          Widget build(BuildContext context) => const Placeholder();
        }
        """)
        file_path = self.temp_path / "card.dart"
        file_path.write_text(code_content, encoding="utf-8")

        result = extract_dart(file_path)
        stem = _file_stem(file_path)
        by_label = {n["label"]: n for n in result["nodes"]}
        by_id = {n["id"]: n for n in result["nodes"]}

        # The class doc stays on the class, not on its constructor.
        self.assertEqual(by_label["Card"]["doc"], "A tappable card.")

        # Each constructor is its own node, and the unnamed one does not collide
        # with the class.
        unnamed = by_id[_make_id(stem, "Card.new")]
        self.assertEqual(unnamed["label"], "Card()")
        self.assertEqual(unnamed["doc"], "Creates a card.")
        self.assertNotEqual(unnamed["id"], by_label["Card"]["id"])

        named = by_id[_make_id(stem, "Card.fromJson")]
        self.assertEqual(named["doc"], "Creates a card from JSON.")

        # `Card._()` normalizes to nothing and would otherwise collapse onto the
        # class node, or onto the file node (#2738).
        private = by_id[_make_id(stem, "Card.private")]
        self.assertEqual(private["doc"], "Internal, test-only.")

        # A constructor is contained by its class.
        contains = {
            e["target"]
            for e in result["edges"]
            if e["source"] == by_label["Card"]["id"]
            and e.get("context") == "dartdoc_constructor"
        }
        self.assertEqual(
            contains,
            {unnamed["id"], named["id"], private["id"]},
        )

        # A `this.x` parameter documents the field it forwards to, and the field's
        # own node is the one that carries it.
        color = by_id[_make_id(stem, "color")]
        self.assertEqual(color["doc"], "The surface color.")
        self.assertEqual(by_id[_make_id(stem, "onTap")]["doc"], "Called on tap.")
        # A plain parameter with no matching field is bound too.
        self.assertEqual(
            by_id[_make_id(stem, "padding")]["doc"], "How far the content is inset."
        )
        # An undocumented parameter (super.key) is not pulled in.
        self.assertNotIn(_make_id(stem, "key"), by_id)

        params = {
            e["target"]
            for e in result["edges"]
            if e["source"] == unnamed["id"] and e.get("context") == "dartdoc_parameter"
        }
        self.assertEqual(
            params,
            {_make_id(stem, "color"), _make_id(stem, "onTap"), _make_id(stem, "padding")},
        )

        # A method doc still binds to the method.
        self.assertEqual(by_id[_make_id(stem, "build")]["doc"], "Builds the card.")

    def test_dartdoc_skips_intervening_annotations_and_comments(self):
        """The block documents the first line below it that is not itself
        documentation."""
        code_content = textwrap.dedent("""
        /// The answer.
        // a plain implementation note
        @Deprecated('use answer2')
        const int answer = 42;
        """)
        file_path = self.temp_path / "answer.dart"
        file_path.write_text(code_content, encoding="utf-8")

        result = extract_dart(file_path)
        by_label = {n["label"]: n for n in result["nodes"]}
        self.assertEqual(by_label["answer"]["doc"], "The answer.")

    def test_dartdoc_constructor_call_is_not_mistaken_for_a_declaration(self):
        """`Padding(` inside a build method is a call, not a constructor: only a
        name matching the ENCLOSING type declares one."""
        code_content = textwrap.dedent("""
        class Page extends StatelessWidget {
          Widget build(BuildContext context) {
            /// not a declaration
            return Padding(padding: EdgeInsets.zero);
          }
        }
        """)
        file_path = self.temp_path / "page.dart"
        file_path.write_text(code_content, encoding="utf-8")

        result = extract_dart(file_path)
        stem = _file_stem(file_path)
        ids = {n["id"] for n in result["nodes"]}
        self.assertNotIn(_make_id(stem, "Padding.new"), ids)

    def test_dartdoc_survives_a_normalized_id_collision(self):
        """Node IDs strip leading underscores, so a private field and a parameter
        named after it are one node. Whichever pass gets there first names the
        node; the doc must still land on it."""
        code_content = textwrap.dedent("""
        class Filter {
          final Object _field;

          /// Builds a filter.
          Filter(
            /// The field to filter on.
            Object field,
          );
        }
        """)
        file_path = self.temp_path / "filter.dart"
        file_path.write_text(code_content, encoding="utf-8")

        result = extract_dart(file_path)
        stem = _file_stem(file_path)
        self.assertEqual(_make_id(stem, "_field"), _make_id(stem, "field"))
        node = next(n for n in result["nodes"] if n["id"] == _make_id(stem, "field"))
        self.assertEqual(node["doc"], "The field to filter on.")


    def test_dartdoc_does_not_leak_into_external_nodes(self):
        """A referenced external type that shares a name with a documented local
        symbol must not inherit the local doc."""
        code_content = textwrap.dedent("""
        /// The local repository implementation.
        class Repository {}

        void lookup() {
          final other = locator<Session>();
        }
        """)
        file_path = self.temp_path / "repo.dart"
        file_path.write_text(code_content, encoding="utf-8")

        result = extract_dart(file_path)
        session = next(n for n in result["nodes"] if n["id"] == _make_id("Session"))
        self.assertIsNone(session["source_file"])
        self.assertNotIn("doc", session)

    def test_dartdoc_ignores_directive_only_blocks(self):
        """A doc block that holds only @docImport lines has no prose, so it must
        not produce a bogus doc."""
        code_content = textwrap.dedent("""
        /// @docImport 'elevated_button.dart';
        /// @docImport 'ink_well.dart';
        library;

        class Plain {}
        """)
        file_path = self.temp_path / "plain.dart"
        file_path.write_text(code_content, encoding="utf-8")

        result = extract_dart(file_path)
        file_node = next(n for n in result["nodes"] if n["label"] == "plain.dart")
        self.assertNotIn("doc", file_node)

    def test_dartdoc_is_prose_not_markup(self):
        """Dartdoc renders inline HTML (all ~8.8k icon constants in Flutter's
        icons.dart are documented as an <i> tag), but the text must read as prose.
        Autolinks are not tags and must survive."""
        icon_doc = _parse_dartdoc(
            '<i class="material-icons md-36">help_outline</i> '
            '&#x2014; material icon named "help outline".'
        )
        self.assertEqual(
            icon_doc["doc"], 'help_outline \u2014 material icon named "help outline".'
        )

        link_doc = _parse_dartdoc("See <https://m3.material.io/x> for details.")
        self.assertEqual(link_doc["doc"], "See <https://m3.material.io/x> for details.")

    def test_dartdoc_is_not_truncated(self):
        """Long dartdoc keeps every paragraph — consumers that want the one-line
        summary take the first one, which is dartdoc's own convention."""
        body = "\n\n".join([" ".join(["word"] * 200)] * 4)
        parsed = _parse_dartdoc(body)
        self.assertEqual(len(parsed["doc"].split("\n\n")), 4)
        self.assertGreater(len(parsed["doc"]), 3000)
        self.assertFalse(parsed["doc"].endswith("\u2026"))
    def test_part_of_ids_stay_in_the_callers_path_space(self):
        """#3522: a part file's symbols must share the library's id namespace.

        `extract_dart` was resolving the `part of` target to an absolute path before
        minting ids, while every non-part file minted from the path it was called with.
        Called with relative paths, one Dart library then occupied two id namespaces: the
        part's symbols carried an absolute-derived prefix that encoded the machine's
        directory layout, and `extract`'s id-canonicalization pass could not repair them
        (its remap keys come from the item's own `source_file`, which is the child).
        """
        lib_dir = self.temp_path / "lib" / "core" / "settlement"
        lib_dir.mkdir(parents=True)
        (lib_dir / "settlement.dart").write_text(
            "library settlement;\npart 'derive.dart';\n\nclass Settlement {}\n", encoding="utf-8")
        (lib_dir / "derive.dart").write_text(
            "part of 'settlement.dart';\n\nclass DeriveHelper {}\n", encoding="utf-8")

        cwd = Path.cwd()
        os.chdir(self.temp_path)
        try:
            rel = Path("lib/core/settlement")
            library_nodes = extract_dart(rel / "settlement.dart")["nodes"]
            part = extract_dart(rel / "derive.dart")
        finally:
            os.chdir(cwd)

        library_id = next(n for n in library_nodes if n["label"] == "settlement.dart")["id"]
        self.assertEqual(library_id, "lib_core_settlement_settlement_dart")

        helper = next(n for n in part["nodes"] if n["label"] == "DeriveHelper")
        defines = next(e for e in part["edges"]
                       if e["target"] == helper["id"] and e["relation"] == "defines")
        # One namespace: the part's defines edge lands on the library's own file node, and
        # no id carries the absolute prefix.
        self.assertEqual(defines["source"], library_id)
        self.assertTrue(helper["id"].startswith("lib_core_settlement_settlement_"), helper["id"])
        absolute_marker = _make_id(str(self.temp_path)).split("_")[0]
        for node in part["nodes"]:
            self.assertFalse(node["id"].startswith(absolute_marker + "_"), node["id"])


class TestDartImportResolution(unittest.TestCase):
    """Dart import/export URIs must land on the id of the file they name (#2329).

    Before this, every Dart import edge targeted a bare string node with
    source_file=None, so reverse traversal ("who imports this file", `affected`)
    returned nothing on Dart while Python and TypeScript resolved.
    """

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name).resolve()
        _DART_PACKAGE_INDEX_CACHE.clear()

    def tearDown(self):
        _DART_PACKAGE_INDEX_CACHE.clear()
        self.temp_dir.cleanup()

    def _pkg(self, name, at=".", workspace=None):
        d = (self.root / at).resolve()
        (d / "lib").mkdir(parents=True, exist_ok=True)
        body = "name: {}\n".format(name)
        if workspace:
            body += "workspace:\n" + "".join("  - {}\n".format(m) for m in workspace)
        (d / "pubspec.yaml").write_text(body)
        return d

    def _write(self, pkg_dir, rel, text=""):
        f = pkg_dir / "lib" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(textwrap.dedent(text))
        return f

    def _import_targets(self, path):
        out = extract_dart(path)
        return {
            e["target"]
            for e in out["edges"]
            if e["relation"] in ("imports", "exports")
        }

    def test_relative_import_targets_the_real_file_node(self):
        pkg = self._pkg("app")
        target = self._write(pkg, "core/data/auth_repository.dart", "class AuthRepo {}")
        importer = self._write(
            pkg, "features/auth/login.dart",
            "import '../../core/data/auth_repository.dart';",
        )
        self.assertIn(_make_id(str(target)), self._import_targets(importer))

    def test_package_import_of_own_package_resolves_through_pubspec_name(self):
        pkg = self._pkg("app")
        target = self._write(pkg, "config/theme.dart", "class Theme {}")
        importer = self._write(
            pkg, "features/home.dart", "import 'package:app/config/theme.dart';"
        )
        self.assertIn(_make_id(str(target)), self._import_targets(importer))

    def test_excess_parent_segments_clamp_at_the_package_root(self):
        """A relative uri is resolved against the library's own `package:` uri, and
        RFC 3986 drops `..` segments that would escape the base. So from
        `package:app/core/data/x.dart` an import of `../../../features/y.dart`
        resolves to `package:app/features/y.dart` — real, compiling Dart that a
        plain filesystem join reports as a miss (it escapes `lib/`)."""
        pkg = self._pkg("app")
        target = self._write(pkg, "features/auth/auth_repository.dart", "class AuthRepo {}")
        importer = self._write(
            pkg, "core/data/prefs.dart",
            "import '../../../features/auth/auth_repository.dart';",
        )
        self.assertIn(_make_id(str(target)), self._import_targets(importer))

    def test_export_resolves_like_import(self):
        pkg = self._pkg("app")
        target = self._write(pkg, "models/user.dart", "class User {}")
        importer = self._write(pkg, "models.dart", "export 'models/user.dart';")
        self.assertIn(_make_id(str(target)), self._import_targets(importer))

    def test_workspace_sibling_package_resolves(self):
        self._pkg("root", workspace=["apps/app", "packages/shared"])
        app = self._pkg("app", at="apps/app")
        shared = self._pkg("shared", at="packages/shared")
        target = self._write(shared, "pricing.dart", "class Pricing {}")
        importer = self._write(
            app, "main.dart", "import 'package:shared/pricing.dart';"
        )
        self.assertIn(_make_id(str(target)), self._import_targets(importer))

    def test_sdk_and_third_party_imports_stay_external(self):
        pkg = self._pkg("app")
        importer = self._write(
            pkg, "main.dart",
            """\
            import 'dart:async';
            import 'package:flutter/material.dart';
            import 'package:app/missing.dart';
            """,
        )
        targets = self._import_targets(importer)
        for raw in ("dart:async", "package:flutter/material.dart", "package:app/missing.dart"):
            self.assertIn(_make_id(raw), targets, raw)

    def test_outside_lib_does_not_clamp(self):
        """In bin/ or tool/ the library's base really is a file uri, so an escaping
        `..` is a genuine miss and must stay external rather than silently
        clamping onto an unrelated file."""
        pkg = self._pkg("app")
        self._write(pkg, "helper.dart", "class Helper {}")
        (pkg / "bin").mkdir(exist_ok=True)
        script = pkg / "bin" / "run.dart"
        script.write_text("import '../../../lib/helper.dart';")
        self.assertIn(_make_id("../../../lib/helper.dart"), self._import_targets(script))

    def test_dot_segments_in_the_importing_files_own_path_are_normalized(self):
        """The importing file's own path may carry `.`/`..` segments (a scan rooted
        through one, a symlinked corpus). Both the `lib/` root and the start
        directory are resolved before the relative walk, so those segments never
        shift the result or the clamping."""
        pkg = self._pkg("app")
        target = self._write(pkg, "features/auth/repo.dart", "class Repo {}")
        self._write(pkg, "core/data/prefs.dart", "")
        (pkg / "lib" / "core" / "zzz").mkdir(parents=True, exist_ok=True)
        noisy = str(pkg / "lib" / "core" / "zzz" / ".." / "data" / "prefs.dart")
        clean = str(pkg / "lib" / "core" / "data" / "prefs.dart")
        for path in (clean, noisy):
            for raw in ("../../features/auth/repo.dart",        # exact
                        "../../../features/auth/repo.dart"):    # one too many: clamps
                _DART_PACKAGE_INDEX_CACHE.clear()
                self.assertEqual(_resolve_dart_import_target(raw, path), target, (path, raw))

    def test_resolver_returns_none_for_unresolvable_uris(self):
        pkg = self._pkg("app")
        f = self._write(pkg, "main.dart", "")
        for raw in ("", "dart:core", "package:other/x.dart", "package:app", "./gone.dart"):
            self.assertIsNone(_resolve_dart_import_target(raw, str(f)), raw)


if __name__ == "__main__":
    unittest.main()
