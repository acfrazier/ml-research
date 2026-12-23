manifest {
    apiVersion = 2,
    name = "Lesser Demons Bolt Mage",
    version = "1.0.0",
    author = "dave",
    description = "Casts Fire Bolt with Water Bolt fallback against Lesser Demons using native magic combat.",
    category = "Combat",
    tags = { "magic", "demons", "combat" },
    settings = {
        use_prayer = { type = "boolean", default = true, label = "Use Prayer" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        local magic = api.stat("magic")
        local res = api.combat.fight({
            target = { npcId = { 82 } },
            pick = "nearest",
            style = "magic",
            spells = { "Fire Bolt", "Water Bolt" },
            fallbackSpells = true,
            prayer = api.settings.bool("use_prayer", true),
            food = true,
            budgetTicks = 150,
        })
        if res.kind == "done" and res.value and res.value.report then
            local r = res.value.report
            api.log("Mage casts:", r.casts, "magic lvl:", magic and magic.level or 0)
        end
        api.wait()
    end,
}
